"""Проверка коротких запросов без обращения к модели."""
import unittest
from unittest.mock import patch

from backend.common.llm_client import local_server
from backend.fields.extractor import assess_fact
from backend.fields.field_schemas import Deadline
from backend.fields.field_windows import LIMIT, details, windows

from eval.common import select_documents
from eval.fields.scoring import retrieval_checks


def clause(cid, text, start=0):
    return dict(id=cid, text=text, start=start, end=start + len(text), section="Приложение")


class WindowTests(unittest.TestCase):
    def test_select_documents(self):
        docs = [dict(id="D01"), dict(id="D02")]
        self.assertEqual(select_documents(docs, None, ["D02", "D01", "D02"]), docs[::-1])
        self.assertEqual(select_documents(docs, 1), docs[:1])
        with self.assertRaises(ValueError):
            select_documents(docs, None, ["D09"])

    def test_evidence_inside_slice(self):
        quote = "Оказать услуги в течение 3 рабочих дней."
        text = ("Цена за штуку\n" * 280) + quote + "\n" + ("Цена за штуку\n" * 300)
        c = clause("app1", text, 120)
        batch, = windows("performance", {"app1": c})
        self.assertEqual(batch["app1"]["text"], quote)
        fact = assess_fact(Deadline(category="Исполнение", action="Услуги", party="Исполнитель",
                                    term="3 рабочих дней", trigger=None, day_type="рабочие",
                                    sources=[dict(clause_id="app1", quote=quote)]), batch)
        self.assertNotIn("review_reason", fact)
        start = 120 + text.index(quote)
        self.assertEqual(fact["sources"][0]["start"], start)
        self.assertEqual(fact["sources"][0]["end"], start + len(quote))
        row = dict(id="x", status="stated", attributes=dict(category="Исполнение"),
                   evidence_sets=[["q"]])
        req = dict(task="performance", **details(batch))
        ev = dict(q=fact["sources"][0])
        self.assertEqual(retrieval_checks([row], [req], ev)["x"], ["performance"])
        for a, b in [(120, 130), (start - 1, start + 5), (start, start + len(quote) + 1)]:
            outside = dict(q=dict(clause_id="app1", start=a, end=b))
            self.assertEqual(retrieval_checks([row], [req], outside)["x"], [])

    def test_long_clause_has_no_gaps(self):
        c = clause("3.4", "А" * (3 * LIMIT + 1), 300)
        end = c["start"]
        for batch in windows("payment", {"3.4": c}):
            part = batch["3.4"]
            self.assertLessEqual(part["start"], end)
            self.assertLessEqual(len(part["text"]), LIMIT)
            self.assertGreater(part["end"], end)
            end = part["end"]
        self.assertEqual(end, c["end"])

    def test_warranty_link_and_single_validity(self):
        subset = {str(i): clause(str(i), "Поставка товара.") for i in range(6)}
        subset["7.1"] = clause("7.1", "Гарантийный срок 2 месяца с момента подписания акта.")
        subset["7.2"] = clause("7.2", "Гарантийный срок при расторжении исчисляется со дня отказа.")
        batches = list(windows("performance", subset))
        self.assertIn({"7.1", "7.2"}, [set(batch) for batch in batches])
        self.assertTrue(all(0 < len(b) <= 4 for b in batches))
        subset["10"] = clause("10", "Договор вступает в силу в день заключения.")
        self.assertIn({"10": subset["10"]}, list(windows("validity", subset)))
        self.assertEqual(list(windows("group", subset)), [subset])

    def test_only_local_clients_excluded_from_proxy(self):
        with patch("backend.common.llm_client.proxy_bypass", return_value=True):
            self.assertTrue(local_server("http://127.0.0.1:1234/v1"))
            self.assertFalse(local_server("https://example.org/v1"))
        with patch("backend.common.llm_client.proxy_bypass", return_value=False):
            self.assertFalse(local_server("http://localhost:1234/v1"))
