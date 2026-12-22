"""Проверка извлечения полей. Из корня проекта: .venv/bin/python -m eval.fields --limit 2"""
import argparse
import json
import os
from collections import Counter
from datetime import datetime
from time import monotonic

from dotenv import dotenv_values

from backend.common.segment import segment_text
from backend.fields.card_store import read_card
from backend.fields.extractor import GROUPS, extract_fields, extraction_strategy

from ..common import GOLD, RESULTS, ROOT, fraction, load_document, select_documents
from .scoring import evaluate_card


def run_document(doc, folder, cached, *, groups=None, temperature=0.0):
    extracted = load_document(doc, folder)
    text = extracted.text
    if groups:
        doc = dict(doc, annotated_groups=[k for k in doc["annotated_groups"] if k in groups])
    if cached:
        card = read_card(text)
        if card is None:
            raise FileNotFoundError("Нет сохранённой карточки. Запустите без --cached.")
    else:
        card = extract_fields(segment_text(text), groups=groups, temperature=temperature,
                              table_offsets=extracted.table_offsets)
    return evaluate_card(doc, card, text)


def summarize(results):
    totals = {key: Counter() for key in GROUPS if any(key in r.get("groups", {}) for r in results)}
    attributes = {}
    for result in results:
        for key, group in result.get("groups", {}).items():
            totals[key].update(group.get("retrieval", {}))
            calls = [r for r in group.get("requests", []) if r.get("method") == "llm"]
            totals[key].update(llm_calls=len(calls),
                               llm_empty=sum(r.get("records") == 0 and r["status"] == "ok" for r in calls),
                               llm_errors=sum(r["status"] == "error" for r in calls))
            if group["status"] == "error":
                totals[key]["errors"] += 1
            else:
                totals[key].update(group["counts"])
                for item in group["items"]:
                    for name, ok in item.get("attribute_matches", {}).items():
                        stat = attributes.setdefault(f"{key}.{name}", {"correct": 0, "expected": 0})
                        stat["correct"] += int(ok)
                        stat["expected"] += 1
    overall = Counter()
    for counts in totals.values():
        overall.update(counts)
    print(f"\n{'Группа':<24} {'Значения':<18} {'+ цитаты':<18} {'Атрибуты':<20} {'Retrieval Recall':<19} {'Со *':>5}")
    for key, counts in [*totals.items(), ("total", overall)]:
        title = GROUPS[key][0] if key in GROUPS else "ВСЕГО"
        n = counts["expected"]
        print(f"{title:<24} {fraction(counts['matched_values'], n):<18} "
              f"{fraction(counts['matched_verified'], n):<18} "
              f"{fraction(counts['matched_attributes'], counts['attributes']):<20} "
              f"{fraction(counts['retrieved'], counts['retrieval_expected']):<19} {counts['review_facts']:>5}")
        for metric, numerator, denominator in (
            ("retrieval_recall", "retrieved", "retrieval_expected"),
            ("value_recall", "matched_values", "expected"),
            ("verified_recall", "matched_verified", "expected"),
            ("attribute_recall", "matched_attributes", "attributes"),
        ):
            counts.setdefault(numerator, 0)
            counts.setdefault(denominator, 0)
            counts[metric] = counts[numerator] / counts[denominator] if counts[denominator] else None
    if overall["llm_calls"]:
        print(f"Запросов извлечения к LLM: {overall['llm_calls']}, пустых ответов: {overall['llm_empty']}, "
              f"ошибок: {overall['llm_errors']}.")
    if overall["absence_tests"]:
        print("Нет фиксированной цены:", fraction(overall["absence_correct"], overall["absence_tests"]))
    print(f"Без пары среди прогнозов: {overall['unpaired']}. "
          f"На ручную проверку в эталоне: {overall['manual']}.")
    for name, stat in attributes.items():
        stat["recall"] = stat["correct"] / stat["expected"]
    print("Значений совпало среди записей со *:", overall["matched_review"])
    print("Сравнение строгое после нормализации. Перефразировки могут дать расхождение.")
    return {"by_group": totals, "by_attribute": attributes, "total": overall}


def main():
    parser = argparse.ArgumentParser(prog="python -m eval.fields", description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--docs", nargs="+", type=str.upper, help="Договоры по ID, например D06 D08")
    selection.add_argument("-n", "--limit", type=int, help="Первые N договоров из JSON (по умолчанию все)")
    mode_args = parser.add_mutually_exclusive_group()
    mode_args.add_argument("--groups", nargs="+", choices=list(GROUPS), help="Проверить выбранные группы без маршрутизатора")
    mode_args.add_argument("--subject-only", dest="groups", action="store_const", const=["subject"],
                           help="Сокращение для --groups subject")
    mode_args.add_argument("--deadlines-only", dest="groups", action="store_const", const=["deadlines"],
                           help="Сокращение для --groups deadlines")
    mode_args.add_argument("--cached", action="store_true", help="Читать сохранённые карточки без вызова LLM")
    parser.add_argument("--temperature", type=float, default=0.0, help="Температура извлечения от 0 до 2")
    args = parser.parse_args()
    if not 0 <= args.temperature <= 2:
        parser.error("--temperature должна быть от 0 до 2")
    dataset = json.loads(GOLD.read_text(encoding="utf-8"))
    try:
        docs = select_documents(dataset["documents"], args.limit, args.docs)
    except ValueError as exc:
        parser.error(str(exc))
    started = datetime.now().astimezone()
    mode = "cached" if args.cached else "fresh"
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"fields_{mode}_{started:%Y%m%d_%H%M%S_%f}.json"
    results = []
    if args.groups:
        args.groups = list(dict.fromkeys(args.groups))
    strategy = "cached" if args.cached else extraction_strategy(args.groups)
    print("Стратегия:", strategy)
    report = {"strategy": strategy, "started": started.isoformat(), "mode": mode, "dataset": str(GOLD.relative_to(ROOT)),
              "version": dataset["version"], "selected": [d["id"] for d in docs], "documents": results}
    if not args.cached:
        report["temperature"] = args.temperature
        report["model"] = os.environ.get("LLM_MODEL", dotenv_values(ROOT / ".env").get("LLM_MODEL"))
    errors = 0
    for index, doc in enumerate(docs, 1):
        print(f"[{index}/{len(docs)}] {doc['id']}  {doc['filename']}", flush=True)
        result = {"id": doc["id"], "filename": doc["filename"]}
        before = monotonic()
        try:
            groups = run_document(doc, ROOT / dataset["source_dir"], args.cached,
                                  groups=args.groups, temperature=args.temperature)
        except Exception as exc:
            # Не выводим тело ответа провайдера и не записываем секреты в отчёт.
            message = str(exc) if type(exc) in (FileNotFoundError, ValueError) else type(exc).__name__
            result["error"] = message
            errors += 1
            print(f"  Ошибка: {message}", flush=True)
        else:
            result["groups"] = groups
            failed = [key for key, group in groups.items() if group["status"] == "error" or group.get("failed_tasks")]
            if failed:
                errors += len(failed)
                print("  Ошибка извлечения:", ", ".join(failed))
            counts = Counter()
            for group in groups.values():
                counts.update(group.get("counts", {}))
            print("  Совпало по значениям:", fraction(counts["matched_values"], counts["expected"]),
                  flush=True)
        result["elapsed_seconds"] = round(monotonic() - before, 2)
        results.append(result)
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    report["summary"] = summarize(results)
    report["errors"] = errors
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Отчёт: {path}")
    if errors:
        print(f"Ошибок: {errors}. Полные сбои исключены, частичные результаты сохранены. Проверьте failed_tasks.")
    return int(bool(errors))
