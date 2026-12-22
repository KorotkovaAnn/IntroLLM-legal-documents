import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend import main
from backend.common.table_cells import legacy_cell_offsets
from backend.rag import document_chat as chat
from backend.rag.chat_tables import read_contract_tables
from tests.test_document_chat import Model


def clause(text, cid="app1", start=10):
    return dict(id=cid, section="Приложение", number=None, start=start, end=start+len(text), text=text)


HEADER = ("Начало поставки товара | Окончание поставки товара | "
          "Окончание этапа (включая поставки, приемки и оплаты)")
SCHEDULE = ("График поставки\n"
            f"1 этап\n{HEADER}\n01.03.2027 | 05.03.2027 | 22.04.2027\n"
            f"2 этап\n{HEADER}\n01.09.2027 | 05.09.2027 | 21.10.2027\nПоставщик")
PAYMENT = ("3.5. Срок оплаты по каждому этапу – в течение 9 рабочих дней с даты подписания "
           "Заказчиком документа о приемке.")
SPLIT = ("Спецификация\n| № | Наименование товара | Источник финансирования | Ед. изм. | Количество |\n"
         "| 1 | Лента | Бюджет | м | 1,2 |\n| | | Фонд | | 2,35 |\n")
VOLUME = "Какой общий объём ленты по источникам финансирования?"
PERIODS = "На какие даты приходятся поставки первого и последнего этапов?"


class TableChatTests(unittest.TestCase):
    def test_quantity_uses_decimal_and_same_goods_and_units(self):
        parts = read_contract_tables(VOLUME, [clause(SPLIT)])
        self.assertEqual(len(parts), 1)
        self.assertEqual(parts[0]["cells"]["quantities"], {"Бюджет": "1,2", "Фонд": "2,35"})
        self.assertIn("1,2 + 2,35 = 3,55 м", parts[0]["text"])
        self.assertEqual(parts[0]["sources"][0]["quote"], SPLIT.rstrip())
        for bad in (SPLIT.replace("Фонд | |", "Фонд | кг |"), SPLIT.replace("Фонд", "Бюджет"),
                    SPLIT.replace("2,35", "—"), SPLIT.replace("| | | Фонд", "| 2 | Шнур | Фонд")):
            self.assertEqual(read_contract_tables(VOLUME, [clause(bad)]), [])
        self.assertEqual(read_contract_tables(VOLUME, [clause(SPLIT), clause(SPLIT, "app2")]), [])
        self.assertEqual(read_contract_tables("Сколько денег по источникам?", [clause(SPLIT)]), [])

    def test_stage_selection_and_ambiguous_schedule(self):
        parts = read_contract_tables(PERIODS, [clause(SCHEDULE)])
        self.assertEqual([p["cells"]["stage"] for p in parts], [1, 2])
        self.assertIn("с 01.09.2027 по 05.09.2027", parts[-1]["text"])
        self.assertNotIn("21.10.2027", parts[-1]["text"])
        for part in parts:
            src = part["sources"][0]
            self.assertEqual(src["quote"], SCHEDULE[src["start"]-10:src["end"]-10])
        self.assertFalse(read_contract_tables("Когда поставка этапа 3?", [clause(SCHEDULE)]))
        self.assertFalse(read_contract_tables(PERIODS, [clause(SCHEDULE.replace("05.09", "31.09"))]))
        self.assertFalse(read_contract_tables(PERIODS, [clause(SCHEDULE), clause(SCHEDULE, "app2")]))
        self.assertFalse(read_contract_tables("Пеня при нарушении срока оплаты этапа?", [clause(SCHEDULE)]))

    def test_separate_delivery_completion_and_payment_sources(self):
        q = "Когда завершить приёмку и оплату последней партии по графику?"
        parts = read_contract_tables(q, [clause(SCHEDULE), clause(PAYMENT, "3.5")])
        self.assertEqual(len(parts), 2)
        self.assertIn("05.09.2027", parts[0]["text"])
        self.assertIn("21.10.2027", parts[0]["text"])
        self.assertIn("9 рабочих дней", parts[1]["text"])
        self.assertEqual([p["sources"][0]["clause_id"] for p in parts], ["app1", "3.5"])
        self.assertEqual(parts[1]["sources"][0]["quote"], PAYMENT)
        self.assertEqual(len(read_contract_tables(q, [clause(SCHEDULE)])), 1)

    def test_classic_table_draft_reaches_coverage_and_trace(self):
        model = Model([], facts=["Первый этап?", "Последний этап?"])
        diagnostics, trace = {}, []
        with patch.object(chat, "get_model", return_value=model), patch.object(chat, "retrieve", return_value=[]):
            answer = chat.ask("a"*32, chat.ChatRequest(question=PERIODS), [clause(SCHEDULE)],
                              trace=trace, diagnostics=diagnostics)
        self.assertTrue(answer["complete"])
        self.assertEqual(answer["route"], "single")
        self.assertEqual(model.reports, 0)
        self.assertEqual(len(diagnostics["table_tool"]), 2)
        self.assertEqual(diagnostics["assessments"][0]["method"], "read_contract_tables")
        self.assertEqual(len(trace), 1)
        for hit, part in zip(trace[0], answer["parts"], strict=True):
            self.assertNotIn("cells", part)
            self.assertEqual(hit, {k: v for k, v in part["sources"][0].items() if k != "quote"})

    def test_api_restores_doc_cell_offsets(self):
        raw = ("\rСпецификация\r№\x07Наименование товара\x07Источник финансирования\x07Ед. изм.\x07Количество\x07\x07"
               "1\x07Лента\x07Бюджет\x07м\x0712\x07\x07\x07\x07Фонд\x07\x0713\x07\x07Итого")
        text = raw.replace("\x07", "")
        offsets = legacy_cell_offsets(raw.encode("utf-16le"), text)
        self.assertTrue(offsets)
        self.assertFalse(read_contract_tables(VOLUME, [clause(text, start=0)]))
        parts = read_contract_tables(VOLUME, [clause(text, start=0)], offsets)
        self.assertIn("12 + 13 = 25 м", parts[0]["text"])
        with tempfile.TemporaryDirectory() as tmp, patch.object(main, "TEXT_DIR", Path(tmp)), \
                patch.object(main, "ask") as ask:
            doc = "c"*32
            main.document_path(doc).write_text(text)
            main.document_path(doc).with_suffix(".json").write_text(json.dumps({"table_offsets": offsets}))
            main.document_question(main.DocumentQuestion(document_id=doc, question=VOLUME))
            self.assertEqual(ask.call_args.kwargs["table_offsets"], offsets)
