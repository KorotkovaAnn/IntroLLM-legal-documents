"""Оценка решений агента и покрытия эталонных источников без вызовов LLM."""
from collections import Counter, defaultdict

from ..common import fraction
from ..common.io_utils import load, save


def best_set(groups, hits):
    """Достаточно одной альтернативы, внутри неё нужны все источники."""
    options = [set(group) for group in groups if group]
    best = max(options, key=lambda group: len(group & hits) / len(group))
    return dict(coverage=len(best & hits) / len(best), missing=sorted(best - hits))


def cites(source, ref, text):
    # Агент может процитировать только часть длинного пункта.
    start, end = source["start"], source["end"]
    return (source["clause_id"] == ref["clause_id"] and 0 <= start < end <= len(text)
            and text[start:end] == source["quote"]
            and bool(text[max(start, ref["start"]):min(end, ref["end"])].strip()))


def norm_versions(sources, norms):
    versions = set()
    for source in sources:
        norm = norms.get(source["norm_id"])
        if (norm and source["quote"].strip() and source["quote"] in norm["norm_text"]
                and all(source[k] == norm[k] for k in ("edition_date", "snapshot_date"))):
            versions.add(norm["version_id"])
    return versions


def score_document(doc, row, text, norms):
    checks = defaultdict(list)
    for check in row.get("checks", []):
        checks[check["risk_type"]].append(check)
    results = []
    for target in doc["risks"]:
        kind = target["risk_type"]
        matches = checks[kind]
        check = matches[0] if len(matches) == 1 else {}
        issue = check.get("issue_kind")
        status = check.get("status")
        if "error" in row:
            issue = "technical"
        elif len(matches) != 1:
            issue = "duplicate" if matches else "missing_result"
        elif status not in ("risk_found", "not_found", "insufficient"):
            issue = "invalid_status"
        # Отказ из-за сбоя или битой ссылки не доказывает нехватку данных в договоре.
        predicted = status if issue in (None, "missing", "conflict") else "error"
        cited = {key for group in target["evidence_sets"] for key in group
                 if any(cites(src, doc["evidence"][key], text) for src in check.get("sources", []))}
        clauses = best_set(target["evidence_sets"], cited)
        versions = norm_versions(check.get("norms", []), norms)
        laws = best_set(target["norm_sets"], versions)
        expected = target["gold_label"]
        results.append(dict(id=target["id"], document=doc["id"], risk_type=kind,
                            expected=expected, predicted=predicted, issue_kind=issue,
                            correct=predicted == expected, clauses=clauses, norms=laws,
                            reason=target["reason"], explanation=row.get("error") or check.get("explanation"),
                            norm_review=target["norm_review"]))
    return results


def metrics(rows):
    n = len(rows)
    matrix = defaultdict(Counter)
    for r in rows:
        matrix[r["expected"]][r["predicted"]] += 1
    # Для бинарных метрик нужен известный ответ на вопрос о наличии риска.
    positive = matrix.get("risk_found", Counter())
    negative = matrix.get("not_found", Counter())
    tp, fp = positive["risk_found"], negative["risk_found"]
    fn, tn = positive.total() - tp, negative["not_found"]
    correct = sum(r["correct"] for r in rows)
    supported = sum(r["correct"] and not r["clauses"]["missing"] and not r["norms"]["missing"]
                    for r in rows)

    def ratio(a, b):
        return a / b if b else None

    return dict(total=n, correct=correct, accuracy=ratio(correct, n),
                tp=tp, fp=fp, fn=fn, tn=tn, precision=ratio(tp, tp + fp),
                recall=ratio(tp, tp + fn), f1=ratio(2 * tp, 2 * tp + fp + fn),
                insufficient=sum(r["predicted"] == "insufficient" for r in rows),
                errors=sum(r["predicted"] == "error" for r in rows),
                clause_coverage=ratio(sum(r["clauses"]["coverage"] for r in rows), n),
                norm_coverage=ratio(sum(r["norms"]["coverage"] for r in rows), n),
                correct_with_sources=ratio(supported, n), confusion=matrix)


def percent(value):
    return f"{value:.1%}" if value is not None else "—"


def report(folder, docs, regimes, texts, norms):
    rows, skipped, pending = [], [], []
    for doc in docs:
        key = doc["id"]
        if not regimes[key]:
            skipped.append(key)
            continue
        row = load(folder / f"{key}.json")
        if not row:
            pending.append(key)
            continue
        if row["id"] != key or row["procurement_regime"] != regimes[key]:
            raise ValueError(f"{key}: результат относится к другому договору или режиму")
        rows.extend(score_document(doc, row, texts[key], norms))

    def grouped(field):
        groups = defaultdict(list)
        for r in rows:
            groups[r[field]].append(r)
        return {key: metrics(group) for key, group in groups.items()}

    total = metrics(rows)
    selected = sum(len(doc["risks"]) for doc in docs)
    errors = [r["id"] for r in rows if not r["correct"]]
    result = dict(selected=selected, skipped_no_regime=skipped, pending=pending,
                  metrics=total, by_type=grouped("risk_type"), by_document=grouped("document"),
                  mismatches=errors, checks=rows)
    save(folder / "summary.json", result)
    print(f"Оценено {len(rows)} из {selected}. Без режима: {', '.join(skipped) or '—'}. "
          f"Ожидают запуска: {', '.join(pending) or '—'}.")
    for name, group in [("Итого", total), *result["by_type"].items()]:
        print(name, "· Accuracy", fraction(group["correct"], group["total"]),
              "· Precision", percent(group["precision"]), "· Recall", percent(group["recall"]),
              "· F1", percent(group["f1"]))
    print(f"TP {total['tp']} · FP {total['fp']} · FN {total['fn']} · TN {total['tn']} · "
          f"Недостаточно данных {total['insufficient']} · Сбои {total['errors']}")
    print("Охват пунктов", percent(total["clause_coverage"]), "· Норм", percent(total["norm_coverage"]),
          "· Верный статус со всеми источниками", percent(total["correct_with_sources"]))
    print("Расхождения по статусу:", ", ".join(errors) or "—")
    return result
