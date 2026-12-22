"""Запуск без LLM: .venv/bin/python -m unittest tests.test_fields"""
import json
import unittest
from unittest.mock import patch

from eval.common import GOLD, ROOT, select_documents
from eval.common.normalization import canonical
from eval.fields.runner import run_document
from eval.fields.scoring import evaluate_group


class FieldChecks(unittest.TestCase):
    def test_limit_and_order(self):
        docs = [4, 1, 2]
        self.assertEqual(select_documents(docs, 2), [4, 1])
        self.assertEqual(select_documents(docs, None), docs)
        for limit in (0, -1, 4):
            with self.assertRaises(ValueError):
                select_documents(docs, limit)

    def test_numbers_and_units(self):
        self.assertEqual(canonical("amount", "1 234 567,89 ₽"), canonical("amount", "1234567.89 RUB"))
        self.assertNotEqual(canonical("amount", "100,19 руб."), canonical("amount", "100,91 руб."))
        self.assertNotEqual(canonical("vat", "включено"), canonical("vat", "5%"))
        self.assertNotEqual(canonical("amount_or_rate", "1/300"), canonical("amount_or_rate", "1300"))
        self.assertNotEqual(canonical("term", "7 рабочих дней"), canonical("term", "7 календарных дней"))

    def test_review_and_duplicate(self):
        a = {"amount": "25 RUB", "vat": "5%"}
        row = dict(id="x", status="stated", group="price", attributes=a, evidence_sets=[["x"]])
        src = dict(start=0, end=2, quote="25", clause_id="1")
        fact = dict(attributes=a, sources=[src])
        group = dict(status="unverified", facts=[], review_facts=[fact])
        result = evaluate_group([row, row], group, {"x": src}, {}, "25 руб.")
        self.assertEqual(result["counts"]["matched_values"], 1)
        self.assertEqual(result["counts"]["matched_verified"], 0)
        self.assertEqual(result["counts"]["matched_review"], 1)

    def test_no_price_is_not_a_blank_line_or_an_error(self):
        row = dict(id="p", status="no_fixed_price", attributes=None)
        empty = dict(status="not_found", facts=[])
        self.assertEqual(evaluate_group([row], empty, {}, {}, "")["counts"]["absence_correct"], 1)
        self.assertEqual(evaluate_group([row], {"status": "error"}, {}, {}, "")["status"], "error")
        blank = dict(row, group="price", status="blank", attributes={"amount": None, "vat": None},
                     evidence_sets=[["p"]])
        self.assertEqual(evaluate_group([blank], empty, {"p": {"clause_id": "2"}}, {}, "")["items"][0]["outcome"], "missing")

    def test_evidence_alternatives_and_offsets(self):
        src = dict(start=0, end=2, quote="25", clause_id="1")
        other = dict(start=3, end=5, quote="30", clause_id="2")
        a = {"amount": "25 RUB"}
        row = dict(id="x", status="stated", group="price", attributes=a, evidence_sets=[["a", "b"]])
        group = dict(status="found", facts=[dict(attributes=a, sources=[src])])

        def verified():
            return evaluate_group([row], group, {"a": src, "b": other}, {}, "25 30")["counts"]["matched_verified"]

        self.assertEqual(verified(), 0)
        row["evidence_sets"].append(["a"])
        self.assertEqual(verified(), 1)
        src["quote"] = "99"
        self.assertEqual(verified(), 0)

    @unittest.skipUnless(GOLD.is_file(), "Нет разметки")
    def test_reference_cards(self):
        """Проверяем все имеющиеся исходники с эталонной карточкой вместо вызова модели."""
        gold = json.loads(GOLD.read_text(encoding="utf-8"))
        folder = ROOT / gold["source_dir"]
        if not folder.exists():
            self.skipTest("Нет исходников")
        for doc in gold["documents"]:
            if not (folder / doc["filename"]).exists():
                continue
            with self.subTest(doc=doc["id"]):
                groups = {k: dict(status="not_found", facts=[]) for k in doc["annotated_groups"]}
                for row in reversed(doc["fields"]):
                    if row["status"] in {"absent", "conflict", "no_fixed_price"}:
                        continue
                    group = groups[row["group"]]
                    group["status"] = "found"
                    group["facts"].append(dict(
                        attributes=row["attributes"],
                        sources=[doc["evidence"][k] for k in row["evidence_sets"][0]],
                    ))
                with patch("eval.fields.runner.extract_fields", return_value={"groups": groups}) as extract:
                    output = run_document(doc, folder, cached=False)
                    extract.assert_called_once()
                for key, group in output.items():
                    c = group["counts"]
                    self.assertEqual(c.get("expected", 0), c.get("matched_verified", 0), key)
                    self.assertEqual(c.get("absence_tests", 0), c.get("absence_correct", 0), key)


    def test_normalization_keeps_signs_rates_and_units_distinct(self):
        for key, a, b in [
            ("vat", "нет (НДС не облагается)", "без НДС"),
            ("vat", "в т.ч. НДС 20,0%", "20 %"),
            ("term", "в течение 10 (десяти) рабочих дней", "10 рабочих дней"),
            ("term", "одного часа", "1 час"),
            ("term", "24 (двадцати четырёх) месяцев", "24 месяцев"),
            ("term", "130 (сто тридцать) рабочих дней", "130 рабочих дней"),
            ("goods", "Бензин АИ 95", "Бензин АИ-95"),
        ]:
            with self.subTest(a=a):
                self.assertEqual(canonical(key, a), canonical(key, b))
        for key, a, b in [
            ("vat", "без НДС", "0%"), ("vat", "0,5%", "5%"),
            ("goods", "АИ-92", "АИ 95"), ("goods", "температура -20", "температура 20"),
            ("term", "7 (пяти) рабочих дней", "7 рабочих дней"),
        ]:
            self.assertNotEqual(canonical(key, a), canonical(key, b))
