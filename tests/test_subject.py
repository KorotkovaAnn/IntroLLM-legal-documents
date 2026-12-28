"""Проверка предмета договора и координат цитат без LLM."""
import unittest
from unittest.mock import patch

from langchain_core.runnables import RunnableLambda

from backend.common.table_cells import legacy_cell_offsets
from backend.fields.extractor import extract_fields
from backend.fields.field_schemas import Subject
from backend.fields.subject import subject_contexts, supplies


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

    def test_supply_table_or_full_fallback_without_partial_duplicates(self):
        header = "Спецификация\n| № | Наименование товара | Ед. изм. | Кол-во |\n"
        first = "| 1 | Ручка | шт | 10 |"
        second = "| 2 | Лист | шт | 12 |"
        table = header + first + "\n" + second
        title, clauses = context(table)
        with patch("backend.fields.extractor.get_model") as model:
            group = extract_fields(clauses, groups=["subject"])["groups"]["subject"]
            model.assert_not_called()
        self.assertEqual(group["status"], "found")
        self.assertEqual([r["method"] for r in group["requests"]], ["table"])
        self.assertEqual([f["attributes"]["goods"] for f in group["facts"]], ["Ручка", "Лист"])
        for fact, row in zip(group["facts"], [first, second], strict=True):
            self.assertEqual([(s["clause_id"], s["quote"]) for s in fact["sources"]],
                             [("1.1", title), ("app1", row)])
            for src in fact["sources"]:
                self.assertEqual((title + table)[src["start"]:src["end"]], src["quote"])

        broken = second.replace("12", "")
        _, clauses = context(header + first + "\n" + broken)

        def respond(prompt):
            message = prompt.messages[-1].content
            for fragment in (title, first, broken):
                self.assertIn(fragment, message)
            return Subject(records=[dict(
                kind="Поставка товара", supplier="Поставщик", recipient="Покупатель",
                goods="Лист", quantity=None, unit="шт", sources=[dict(clause_id="app1", quote=broken)])])

        with patch("backend.fields.extractor.get_model") as model:
            model.return_value.with_structured_output.return_value = RunnableLambda(respond)
            group = extract_fields(clauses, groups=["subject"])["groups"]["subject"]
            model.return_value.with_structured_output.assert_called_once_with(Subject, method="json_schema")
        self.assertEqual([r["method"] for r in group["requests"]], ["llm"])
        self.assertEqual(group["status"], "found")
        [fact] = group["facts"]
        self.assertEqual(fact["attributes"]["goods"], "Лист")
        self.assertEqual(fact["quote"], broken)
