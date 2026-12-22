import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import httpx
import numpy as np

from backend.common.segment import segment_text
from backend.rag import retrieval as r


class FakeEmbedder:
    model = "bge-m3:test"
    revision = "digest-a"

    def __init__(self):
        self.inputs = []

    def version(self):
        return self.revision

    def encode(self, inputs):
        self.inputs.extend(inputs)
        vectors = [[1, 0] if any(w in s.lower() for w in ("деньги", "оплат")) else [0, 1] for s in inputs]
        return np.asarray(vectors, dtype="<f4")


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.model = FakeEmbedder()
        for patcher in (patch.object(r, "DB", Path(tmp.name) / "rag.sqlite3"),
                        patch.object(r.Embedder, "configured", return_value=self.model)):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.addCleanup(r.load_index.cache_clear)

    def test_ollama_wire_format(self):
        model = r.Embedder("http://localhost:11434", "bge-m3")
        response = httpx.Response(200, request=httpx.Request("GET", model.url),
                                  json={"models": [{"name": "bge-m3:latest", "digest": "abc"}]})
        with patch.object(httpx, "get", return_value=response):
            self.assertEqual(model.version(), "abc")
        data = ["passage: Сроки", "passage: Цена"]
        response = httpx.Response(200, request=httpx.Request("POST", model.url), json={"embeddings": [[3, 4], [4, 3]]})
        with patch.object(httpx, "post", return_value=response) as post:
            vectors = model.encode(data)
            self.assertEqual(post.call_args.args[0], model.url + "/api/embed")
            self.assertEqual(post.call_args.kwargs["json"], {"model": "bge-m3", "input": data, "truncate": False})
            np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1)
        with patch.object(httpx, "post", side_effect=httpx.ConnectError("offline")):
            with self.assertRaises(r.IndexUnavailable):
                model.encode(data)

    def test_scope_and_reuse(self):
        for digit, marker in (("a", "Первый"), ("b", "Второй")):
            text = f"1.1. {marker}: оплатить за 10 дней.\n1.2. {marker}: прочие условия."
            clauses = segment_text(text)
            hits = r.retrieve(digit * 32, "Когда поступят деньги?", clauses=clauses)
            self.assertEqual(hits[0]["clause_id"], "1.1")
            self.assertTrue(all(marker in h["text"] and h["text"] == text[h["start"]:h["end"]] for h in hits))
        r.load_index.cache_clear()
        r.retrieve("a" * 32, "акт приёмки")
        self.assertEqual(sum(s.startswith("passage: ") for s in self.model.inputs), 4)
        self.assertTrue(self.model.inputs[-1].startswith("query: "))
        self.model.revision = "digest-b"
        r.ensure_index("a" * 32, clauses=segment_text("1.1. Изменение версии."))
        with closing(sqlite3.connect(r.DB)) as db:
            self.assertEqual(db.execute("SELECT COUNT(DISTINCT version) FROM fragments").fetchone()[0], 2)

    def test_demo_search_uses_separate_index(self):
        hits = r.retrieve(r.DEMO_ID, "Срок оплаты")
        self.assertTrue(hits)
        self.assertFalse(r.DB.exists())
        self.assertTrue(r.index_path(r.DEMO_ID).is_file())
        self.model.inputs.clear()
        r.retrieve(r.DEMO_ID, "Условия оплаты")
        self.assertEqual(self.model.inputs, ["query: Условия оплаты"])

    def test_overlapping_offsets_and_atomic_build(self):
        text = "Приложение № 1\n" + "Строка спецификации.\n" * 2000
        clauses = segment_text(text)
        parts = list(r.chunks(clauses))
        self.assertTrue(len(parts) > 16)
        for clause_id, section, start, end, search_text in parts:
            self.assertEqual(clause_id, "app1")
            self.assertEqual(search_text, section + "\n" + text[start:end])
        with patch.object(self.model, "encode", side_effect=[np.ones((16, 2)), r.IndexUnavailable("Сбой")]):
            with self.assertRaises(r.IndexUnavailable):
                r.ensure_index("a" * 32, clauses)
        with closing(sqlite3.connect(r.DB)) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM fragments").fetchone()[0], 0)
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(lambda _: r.ensure_index("a" * 32, clauses), range(2)))
        self.assertEqual(len(self.model.inputs), len(parts))
