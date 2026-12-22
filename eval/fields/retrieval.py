"""Проверка покрытия источников рабочим планом извлечения без вызовов LLM."""
import argparse
from collections import Counter
import json

from backend.common.segment import segment_text
from backend.fields.card_store import read_card
from backend.fields.extractor import extraction_plan, party_source_sections, prepare_extraction, section_outline
from backend.fields.field_windows import details

from ..common import GOLD, ROOT, fraction, load_document, select_documents
from .scoring import retrieval_checks


def check_plan(doc, text, table_offsets=()):
    clauses = segment_text(text)
    outline, membership = section_outline(clauses)
    card = read_card(text)
    reuse = card is not None and card.get("outline") == outline
    groups = {}
    for key in doc["annotated_groups"]:
        sections = set(card["groups"].get(key, {}).get("sections", [])) if reuse else set()
        if key == "parties":
            sections.update(party_source_sections(outline, membership))
        rows = [r for r in doc["fields"] if r["group"] == key]
        plan = extraction_plan(key, clauses, membership, sections)
        _, _, traces, batches = prepare_extraction(key, plan, table_offsets)
        requests = [dict(task=task, **details(batch)) for task, _, batch in batches]
        checks = retrieval_checks(rows, traces + requests, doc["evidence"])
        groups[key] = dict(covered=sum(bool(tasks) for tasks in checks.values()),
                           expected=len(checks), requests=len(requests),
                           missing=[rid for rid, tasks in checks.items() if not tasks],
                           longest=max((r["context_chars"] for r in requests), default=0))
    return groups, reuse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("-n", "--limit", type=int)
    selection.add_argument("--docs", nargs="+", type=str.upper)
    args = parser.parse_args()
    gold = json.loads(GOLD.read_bytes())
    totals = Counter()
    try:
        docs = select_documents(gold["documents"], args.limit, args.docs)
    except ValueError as exc:
        parser.error(str(exc))
    for doc in docs:
        extracted = load_document(doc, ROOT / gold["source_dir"])
        groups, reuse = check_plan(doc, extracted.text, extracted.table_offsets)
        print(doc["id"], "сохранённые маршруты" if reuse else "без маршрутов LLM")
        for key, row in groups.items():
            totals.update({k: row[k] for k in ("covered", "expected", "requests")})
            print(f"  {key:<14} {row['covered']:>2}/{row['expected']} "
                  f"  запросов к LLM {row['requests']}  макс. символов {row['longest']}")
            if row["missing"]:
                print("    Без полного контекста:", ", ".join(row["missing"]))
    print("Итого", fraction(totals["covered"], totals["expected"]), "запросов к LLM:", totals["requests"])


if __name__ == "__main__":
    main()
