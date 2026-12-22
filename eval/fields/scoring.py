"""Строгое сравнение карточки с разметкой. Сходство текста помогает только выбрать пару."""
import re
from collections import Counter

from backend.fields.field_tasks import DEADLINE_CATEGORIES

from ..common.normalization import canonical, normalized


def party_names(row):
    names = row.get("accepted_names", []) or [row["attributes"]["name"]]
    result = {normalized(x) for x in names if x}
    if len(names) == 2:
        result.add(normalized(" ".join(names)))
    return result


def compare(row, predicted, aliases):
    """Проверяем заполненные атрибуты и явно значимые пустые значения."""
    checks = {}
    for key, expected in row["attributes"].items():
        if expected is None and key != "day_type" and not (
                row["status"] == "blank" and key in {"name", "amount", "vat", "amount_or_rate"}):
            continue
        actual = predicted.get(key)
        ok = key in predicted and canonical(key, expected) == canonical(key, actual)
        if actual and key == "name":
            ok = normalized(actual) in party_names(row)
        if actual and key in {"supplier", "recipient", "contractor", "customer", "provider", "party"}:
            ok = ok or normalized(actual) in aliases.get(normalized(expected), set())
        checks[key] = ok
    return checks


def has_sources(row, fact, evidence, text):
    """Хотя бы один полный набор. Смещения цитаты проверяются на тексте договора."""
    covered = set()
    for src in fact.get("sources", []):
        a, b = src.get("start"), src.get("end")
        if not (isinstance(a, int) and isinstance(b, int) and 0 <= a < b <= len(text)):
            continue
        if text[a:b] != src.get("quote"):
            continue
        for keys in row["evidence_sets"]:
            for key in keys:
                ev = evidence[key]
                if ev["clause_id"] == src["clause_id"] and max(a, ev["start"]) < min(b, ev["end"]):
                    covered.add(key)
    return any(keys and covered.issuperset(keys) for keys in row["evidence_sets"])


def similarity(a, b):
    left, right = set(normalized(a).split()), set(normalized(b).split())
    return 2 * len(left & right) / max(1, len(left) + len(right))


def pair_rows(rows, predictions, evidence, aliases, text):
    # Один прогноз нельзя зачесть нескольким эталонам. Сначала полные
    # совпадения, затем близкие пары для диагностики отдельных атрибутов.
    pairs = []
    for i, row in enumerate(rows):
        attrs = row["attributes"]
        clauses = {evidence[k]["clause_id"] for keys in row["evidence_sets"] for k in keys}
        for j, (bucket, fact) in enumerate(predictions):
            actual = fact["attributes"]
            checks = compare(row, actual, aliases)
            exact = all(checks.values())
            if not exact and row["group"] == "deadlines":
                if not checks["category"]:
                    continue
                # Начало и конец могут находиться в одном и том же пункте.
                if (re.search(r"вступлен|начало", normalized(attrs["action"]))
                        and re.search(r"окончан|конец", normalized(actual.get("action")))
                        and not re.search(r"вступлен|начало", normalized(actual.get("action")))):
                    continue
                if "время поставки" in normalized(attrs["action"]) and not re.search(r"час|\d[:.]\d\d", str(actual.get("term"))):
                    continue
            overlap = any(s["clause_id"] in clauses for s in fact["sources"])
            similar = max((similarity(attrs[key], actual[key]) for key in checks
                           if attrs[key] and actual.get(key) and key not in
                           {"kind", "category", "day_type", "party", "initiator", "unit"}), default=0)
            if not (exact or overlap or similar >= 0.5 or row["group"] == "price"):
                continue
            supported = has_sources(row, fact, evidence, text)
            score = (exact, sum(checks.values()) / len(checks),
                     supported and bucket == "facts", supported, overlap, similar, bucket == "facts")
            pairs.append((score, i, j, checks, supported))

    matches, used = {}, set()
    for _, i, j, checks, supported in sorted(pairs, key=lambda x: x[0], reverse=True):
        if i not in matches and j not in used:
            matches[i] = (j, checks, supported)
            used.add(j)
    return matches, used


def evaluate_group(rows, group, evidence, aliases, text):
    if group["status"] == "error":
        return {"status": "error", "excluded": len(rows)}
    preds = [(bucket, item) for bucket in ("facts", "review_facts") for item in group.get(bucket, [])]
    counts = Counter(predicted=len(preds), review_facts=len(group.get("review_facts", [])))
    details, regular = [], []
    for row in rows:
        # В схеме карточки нет отдельных ответов «конфликт» и «срок отсутствует».
        if row["status"] in {"absent", "conflict"}:
            details.append({"id": row["id"], "manual": row["status"], "expected": row["attributes"]})
            counts["manual"] += 1
        elif row["status"] == "no_fixed_price":
            ok = not preds and group["status"] == "not_found"
            counts["absence_tests"] += 1
            counts["absence_correct"] += int(ok)
            details.append({"id": row["id"], "expected": None, "absence_correct": ok})
        else:
            regular.append(row)

    matches, used = pair_rows(regular, preds, evidence, aliases, text)
    for i, row in enumerate(regular):
        item = {"id": row["id"], "expected": row["attributes"], "evidence_sets": row["evidence_sets"]}
        counts["expected"] += 1
        checks = compare(row, {}, aliases)
        if i in matches:
            j, checks, supported = matches[i]
            bucket, fact = preds[j]
            exact = all(checks.values())
            counts["matched_values"] += int(exact)
            counts["matched_review"] += int(exact and bucket == "review_facts")
            counts["matched_verified"] += int(exact and bucket == "facts" and supported)
            item.update(bucket=bucket, prediction=fact, source_overlap=supported,
                        outcome="exact" if exact else "different")
        else:
            item.update(outcome="missing", prediction=None)
        counts["attributes"] += len(checks)
        counts["matched_attributes"] += sum(checks.values())
        item["attribute_matches"] = checks
        item["different_attributes"] = [key for key, ok in checks.items() if not ok]
        details.append(item)
    # В разметке complete_groups не утверждены. Лишние факты показываем отдельно.
    counts["unpaired"] = len(preds) - len(used)
    return {"status": group["status"], "counts": dict(counts), "items": details,
            "unpaired": [{"bucket": bucket, "prediction": fact}
                         for j, (bucket, fact) in enumerate(preds) if j not in used]}


def retrieval_checks(rows, requests, evidence):
    """Хотя бы один полный набор цитат должен попасть в один запрос."""
    def contains(request, ev):
        cid = ev["clause_id"]
        if cid not in request["candidate_ids"]:
            return False
        # До появления окон запросы всегда содержали пункт целиком.
        if "ranges" not in request:
            return True
        span = request["ranges"].get(cid)
        return bool(span and span[0] <= ev["start"] < ev["end"] <= span[1])

    checks = {}
    for row in rows:
        if row["status"] in {"absent", "conflict", "no_fixed_price"}:
            continue
        required = [[evidence[k] for k in keys] for keys in row["evidence_sets"] if keys]
        if required:
            category = row["attributes"].get("category")
            checks[row["id"]] = [
                r["task"] for r in requests
                if DEADLINE_CATEGORIES.get(r["task"], category) == category
                and any(all(contains(r, ev) for ev in refs) for refs in required)
            ]
    return checks


def evaluate_card(doc, card, text):
    aliases = {normalized(r["attributes"]["role"]): party_names(r)
               for r in doc["fields"] if r["group"] == "parties"}
    result = {}
    for key in doc["annotated_groups"]:
        rows = [r for r in doc["fields"] if r["group"] == key]
        group = card["groups"][key]
        scored = evaluate_group(rows, group, doc["evidence"], aliases, text)
        result[key] = scored
        requests = group.get("requests")
        if requests is None and "candidate_ids" in group:
            requests = [{"task": "group", "candidate_ids": group["candidate_ids"]}]
        if requests is None:
            continue
        scored["requests"] = requests
        scored["sections"] = group.get("sections", [])
        scored["failed_tasks"] = group.get("failed_tasks", [])
        checks = retrieval_checks(rows, requests, doc["evidence"])
        scored["retrieval"] = {"retrieved": sum(bool(v) for v in checks.values()),
                               "retrieval_expected": len(checks)}
        for item in scored.get("items", []):
            if item["id"] in checks:
                item["retrieved_by"] = checks[item["id"]]
    return result
