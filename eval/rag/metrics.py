"""Сверка диапазонов текста и раздельный подсчёт поиска, ответов и подтверждений."""
from collections import Counter
import re

from ..common import fraction
from ..common.io_utils import load, save


def covered(ref, hits):
    # Длинный пункт делится на соседние фрагменты при формировании контекста.
    cursor = ref["start"]
    spans = sorted((h["start"], h["end"]) for h in hits if h["clause_id"] == ref["clause_id"])
    for start, end in spans:
        if start > cursor:
            break
        cursor = max(cursor, end)
    return cursor >= ref["end"]


def matched(claim, evidence, hits):
    return any(group and all(covered(evidence[key], hits) for key in group)
               for group in claim["evidence_sets"])


def question_only(text, question):
    """Отсеять вопрос вместо вывода, включая дословно повторённое начало вопроса."""
    text = text.strip().casefold()
    if text.endswith(":") and re.match(r"^(когда|где|что|как\w*|сколько|кто|чем\w*|куда)\b", text):
        return True
    if text.endswith("?") and not re.search(r"[.!?]\s+[а-яa-z]", text):
        return True
    words = re.findall(r"\w+", text)
    return len(words) >= 3 and words == re.findall(r"\w+", question.casefold())[:len(words)]


def score(row, q, evidence):
    counts = Counter(questions=1)
    details = {}
    if "top6" not in row:
        return counts, details
    facts = [c for c in q["required_claims"] if any(c["evidence_sets"])]
    counts.update(retrieved=1, searchable=len(facts), searchable_questions=int(bool(facts)))
    # У старых прогонов сохранена только первая шестёрка. Не достраиваем из неё топ-10.
    batches_by_stage = {"top6": [row["top6"]]}
    if "top10" in row:
        batches_by_stage["top10"] = [row["top10"]]
    if "context" in row:
        batches_by_stage["context"] = row["context"]
    for label, batches in batches_by_stage.items():
        missing = [c["id"] for c in facts if not any(matched(c, evidence, hits) for hits in batches)]
        details[label + "_missed"] = missing
        counts[label] = len(facts)-len(missing)
        counts[label + "_all"] = int(bool(facts) and not missing)
    if "context" not in row:
        return counts, details
    counts.update(attempted=1, context_expected=len(facts))
    initial_missed = set(details.get("top10_missed", details["top6_missed"]))
    recovered = initial_missed - set(details["context_missed"])
    lost = set(details["context_missed"]) - initial_missed
    counts.update(recovered=len(recovered), lost=len(lost))
    if "error" in row:
        counts.update(errors=1, evaluated=1, expected=len(q["required_claims"]),
                      missed_despite_context=counts["context"])
        details.update(error=row["error"], correct=False, grounded=False,
                       answer_missed=[c["id"] for c in q["required_claims"]])
        return counts, details
    parts = row["answer"]["parts"]
    echo = [question_only(p["text"], q["question"]) for p in parts]
    only_questions = bool(parts) and all(echo)
    counts.update(answered=int(bool(parts) and not only_questions), empty=int(not parts),
                  only_questions=int(only_questions), parts=len(parts))
    details["only_questions"] = only_questions
    if "judge" not in row:
        counts.update(judge_errors=int("judge_error" in row))
        return counts, details
    verdict = row["judge"]
    if "fact_checks" in verdict:
        checks = verdict["fact_checks"]
        details["partial_facts"] = [k for k, item in checks.items() if item["status"] == "partial"]
        details["blocked_facts"] = {k: item["error"] for k, item in checks.items() if item["error"]}
    decisions = verdict["facts"] if parts and not only_questions else [False]*len(q["required_claims"])
    missing = [c["id"] for c, ok in zip(q["required_claims"], decisions, strict=True) if not ok]
    faithful = [ok and not repeat for ok, repeat in zip(verdict["supported"], echo, strict=True)]
    correct = bool(parts) and not missing and not verdict["contradiction"]
    # Сохраняем строгие метрики для сопоставления версий. В отдельном
    # показателе не требуем цитату для корректного сообщения о пробеле.
    gaps = [i for i, part in enumerate(parts, 1)
            if correct and q.get("answerability") in {"none", "partial"}
            and part.get("kind") == "not_found" and not part.get("sources")]
    statements = [ok for i, ok in enumerate(faithful, 1) if i not in gaps]
    counts.update(evaluated=1, expected=len(q["required_claims"]), found=sum(decisions),
                  correct=int(correct), grounded=int(correct and all(faithful)),
                  scoped_gaps=len(gaps), statements=len(statements), supported_statements=sum(statements),
                  checked_parts=len(parts), supported=sum(faithful))
    in_context = {c["id"] for c in facts} - set(details["context_missed"])
    counts.update(missed_despite_context=len(in_context.intersection(missing)))
    details.update(answer_missed=missing, correct=correct, grounded=bool(correct and all(faithful)), scoped_gaps=gaps,
                   unsupported=[i for i, ok in enumerate(faithful, 1) if not ok])
    return counts, details


METRICS = {
    "Recall@10": ("top10", "searchable"),
    "Все факты в топ-10": ("top10_all", "searchable_questions"),
    "Recall@6": ("top6", "searchable"),
    "Все факты в топ-6": ("top6_all", "searchable_questions"),
    "Покрытие контекста": ("context", "context_expected"),
    "Полнота фактов в ответе": ("found", "expected"),
    "Корректность ответа": ("correct", "evaluated"),
    "Подтверждённость частей": ("supported", "checked_parts"),
    "Верно и подтверждено": ("grounded", "evaluated"),
    "Подтверждённость утверждений без корректных сообщений о пробелах": ("supported_statements", "statements"),
}


def report(folder, docs):
    total = Counter()
    groups = {}
    details = {}
    for doc in docs:
        for q in doc["chat"]:
            path = folder / (q["id"] + ".json")
            row = load(path)
            counts, info = score(row, q, doc["evidence"])
            details[q["id"]] = info
            total.update(counts)
            for key in (doc["id"], q["answerability"], "kind:" + q["kind"]):
                groups.setdefault(key, Counter()).update(counts)
    print("Поиск", total["retrieved"], "из", total["questions"], "чат", total["attempted"],
          "сбои чата", total["errors"], "пустые ответы", total["empty"],
          "вместо ответа вопрос", total["only_questions"], "оценено", total["evaluated"],
          "сбои Judge", total["judge_errors"])
    metrics = {k: fraction(total[a], total[b]) for k, (a, b) in METRICS.items()
               if not a.startswith("top10") or "top10" in total}
    for kind, title in [("none", "Корректность при отсутствии данных"),
                        ("partial", "Корректность при частичных данных")]:
        group = groups.get(kind, Counter())
        metrics[title] = fraction(group["correct"], group["evaluated"])
    for key, value in metrics.items():
        print(key, value)
    result = dict(metrics=metrics, totals=total, groups=groups, questions=details)
    save(folder / "summary.json", result)
    return result
