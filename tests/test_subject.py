"""Проверка предмета договора и координат цитат без LLM."""
import json
import unittest
from unittest.mock import patch

from langchain_core.runnables import RunnableLambda

from backend.common.segment import segment_text
from backend.common.table_cells import legacy_cell_offsets
from backend.fields.extractor import extract_fields
from backend.fields.field_schemas import Subject
from backend.fields.subject import subject_contexts, supplies

from eval.common import GOLD, ROOT, load_document
from eval.fields.scoring import evaluate_card, retrieval_checks


def context(table):
    title = "1.1. Поставщик обязуется передать товар, а Покупатель принять и оплатить."
    clauses = [
        dict(id="1.1", section="Предмет", start=0, end=len(title), text=title),
        dict(id="app1", section="", start=len(title), end=len(title) + len(table), text=table),
    ]
    return title, clauses


class SubjectTests(unittest.TestCase):
    def test_doc_cells_need_unique_match_and_exact_quotes(self):
        data = ("\rСпецификация\r№\x07Наименование товара\x07Ед. изм.\x07Количество\x07\x07"
                "1\x07Пакет 50 шт.\x07уп.\x071 250\x07\x072\x07Лента\x07м\x071,5\x07\x07Итого")
        raw = data.encode("utf-16le")
        table = data.replace("\x07", "")
        title, clauses = context(table)
        text = title + table
        offsets = legacy_cell_offsets(raw, text)
        self.assertEqual(len(offsets), 1)
        self.assertFalse(legacy_cell_offsets(raw, text + table))
        self.assertFalse(legacy_cell_offsets(raw, text.replace("Лента", "Ткань")))
        ctx = next(subject_contexts(clauses, set()))[2]
        products = supplies(ctx, offsets)
        self.assertEqual([(p.goods, p.quantity, p.unit) for p, _ in products],
                         [("Пакет 50 шт.", "1250", "уп."), ("Лента", "1.5", "м")])
        for _, src in products:
            self.assertEqual(src["quote"], text[src["start"]:src["end"]])

    def test_damaged_table_falls_back_in_full(self):
        table = "Спецификация\n| № | Наименование товара | Ед. изм. | Кол-во |\n| 1 | Ручка | шт | 10 |\n"
        for tail in ("| 2 | Лист | 12 |", "| 3 | Лист | шт | 12 |", "| 2 | Лист | шт | |", "| 2 | Лист",
                     "Всего наименований 2", "| б/н | Бумага | шт | 25 |"):
            with self.subTest(tail=tail):
                _, clauses = context(table + tail)
                ctx = next(subject_contexts(clauses, set()))[2]
                self.assertIn("app1", ctx)
                self.assertFalse(supplies(ctx, ()))

    def test_services_without_route(self):
        _, clauses = context("Спецификация\nНаименование товара\nКоличество")
        clauses[0]["text"] = "Исполнитель обязуется оказывать услуги по ремонту оборудования."
        ctx = next(subject_contexts(clauses, set()))[2]
        self.assertEqual(list(ctx), ["1.1"])
        self.assertFalse(supplies(ctx, ()))
        def respond(prompt):
            self.assertIn("оказывать услуги", prompt.messages[-1].content)
            self.assertNotIn("Спецификация", prompt.messages[-1].content)
            return Subject.model_validate({"records": [dict(
                kind="Оказание услуг", provider="Исполнитель", customer=None, services="Ремонт",
                object_serviced="Оборудование", sources=[dict(clause_id="1.1", quote=clauses[0]["text"])],
            )]})
        with patch("backend.fields.extractor.get_model") as get_model:
            get_model.return_value.with_structured_output.return_value = RunnableLambda(respond)
            card = extract_fields(clauses, groups=["subject"])
            get_model.return_value.with_structured_output.assert_called_once_with(Subject, method="json_schema")
        self.assertEqual(list(card["groups"]), ["subject"])
        self.assertEqual(card["groups"]["subject"]["status"], "found")

    @unittest.skipUnless(GOLD.is_file(), "Нет разметки")
    def test_local_contracts(self):
        dataset = json.loads(GOLD.read_bytes())
        folder = ROOT / dataset["source_dir"]
        for doc in dataset["documents"]:
            if not (folder / doc["filename"]).exists():
                continue
            with self.subTest(doc=doc["id"]):
                x = load_document(doc, folder)
                clauses = segment_text(x.text)
                rows = [r for r in doc["fields"] if r["group"] == "subject"]
                requests = [dict(task=task, candidate_ids=list(ctx))
                            for task, _, ctx in subject_contexts(clauses, set())]
                checks = retrieval_checks(rows, requests, doc["evidence"])
                self.assertTrue(checks and all(checks.values()))
                if not all(r["attributes"]["kind"] == "Поставка товара" for r in rows):
                    continue
                with patch("backend.fields.extractor.get_model", side_effect=AssertionError("Вызов LLM")):
                    card = extract_fields(clauses, table_offsets=x.table_offsets, groups=["subject"])
                result = evaluate_card(dict(doc, annotated_groups=["subject"]), card, x.text)["subject"]
                self.assertEqual(result["counts"]["predicted"], len(rows))
                self.assertEqual(result["counts"]["review_facts"], 0)
                for item in result["items"]:
                    self.assertTrue(item["source_overlap"])
                    self.assertLessEqual(set(item["different_attributes"]), {"goods"})
                    for src in item["prediction"]["sources"]:
                        self.assertEqual(x.text[src["start"]:src["end"]], src["quote"])
