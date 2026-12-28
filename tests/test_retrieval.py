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


class EmbeddingProviderTests(unittest.TestCase):
    def setUp(self):
        self.settings = {
            "EMBEDDING_PROVIDER": "openai",
            "EMBEDDING_BASE_URL": "https://vectors.example/v1/",
            "EMBEDDING_MODEL": "test-vector",
            "EMBEDDING_API_KEY": "vector-key",
            "LLM_API_KEY": "chat-key",
        }
        for patcher in (patch.dict("os.environ", {}, clear=True),
                        patch.object(r, "dotenv_values", return_value=self.settings),
                        patch.object(httpx, "get", side_effect=AssertionError("Unexpected model lookup"))):
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_existing_ollama_settings_still_apply(self):
        self.settings.clear()
        self.settings.update(OLLAMA_BASE_URL="http://localhost:11434/", OLLAMA_EMBED_MODEL="bge-m3")
        self.assertEqual(r.Embedder.configured(), r.Embedder("http://localhost:11434", "bge-m3"))

    def test_missing_settings_never_use_chat_credentials_or_another_server(self):
        for name in ("EMBEDDING_API_KEY", "EMBEDDING_BASE_URL", "EMBEDDING_MODEL"):
            with self.subTest(name=name), patch.dict(self.settings, {name: " "}):
                with self.assertRaisesRegex(r.IndexUnavailable, name):
                    r.Embedder.configured()
        with patch.dict(self.settings, EMBEDDING_PROVIDER="unknown"):
            with self.assertRaisesRegex(r.IndexUnavailable, "EMBEDDING_PROVIDER"):
                r.Embedder.configured()
        for url in ("not-a-url", "https://server/v1/embeddings", "https://server/v1?key=private"):
            with self.subTest(url=url), patch.dict(self.settings, EMBEDDING_BASE_URL=url):
                with self.assertRaisesRegex(r.IndexUnavailable, "EMBEDDING_BASE_URL"):
                    r.Embedder.configured()

    def test_openai_request_reorders_batch_and_normalizes(self):
        model = r.Embedder.configured()
        inputs = ["passage: Первый", "passage: Второй"]
        response = httpx.Response(200, request=httpx.Request("POST", model.url), json={
            "data": [{"index": 1, "embedding": [0, 2]}, {"index": 0, "embedding": [3, 0]}]})
        with patch.object(httpx, "post", return_value=response) as post:
            vectors = model.encode(inputs)
        self.assertEqual(post.call_args.args[0], "https://vectors.example/v1/embeddings")
        self.assertEqual(post.call_args.kwargs["headers"], {"Authorization": "Bearer vector-key"})
        self.assertEqual(post.call_args.kwargs["json"],
                         {"input": inputs, "model": "test-vector", "encoding_format": "float"})
        np.testing.assert_array_equal(vectors, np.eye(2))
        self.assertNotIn("vector-key", repr(model))

    def test_index_depends_on_endpoint_model_and_revision_but_not_api_key(self):
        version = r.Embedder.configured().version()
        with patch.dict(self.settings, EMBEDDING_API_KEY="rotated"):
            self.assertEqual(version, r.Embedder.configured().version())
        for key, value in (("EMBEDDING_BASE_URL", "https://other.example/v1"),
                           ("EMBEDDING_MODEL", "other"), ("EMBEDDING_REVISION", "2")):
            with self.subTest(key=key), patch.dict(self.settings, {key: value}):
                self.assertNotEqual(version, r.Embedder.configured().version())

    def test_reject_invalid_vectors_and_hide_error_body(self):
        model = r.Embedder.configured()
        request = httpx.Request("POST", model.url)
        first = {"index": 0, "embedding": [1, 0]}
        for rows in ([first], [first, first], [first, {"index": 1, "embedding": [0, 0]}],
                     [first, {"index": 1, "embedding": [1]}], [first, {"index": 2, "embedding": [1, 2]}]):
            response = httpx.Response(200, request=request, json={"data": rows})
            with self.subTest(rows=rows), patch.object(httpx, "post", return_value=response):
                with self.assertRaises(r.IndexUnavailable):
                    model.encode(["a", "b"])
        response = httpx.Response(401, request=request, text="invalid vector-key")
        with patch.object(httpx, "post", return_value=response):
            with self.assertRaisesRegex(r.IndexUnavailable, "401") as exc:
                model.encode(["query: Срок"])
        self.assertNotIn("vector-key", str(exc.exception))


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

    def test_dense_top_ten_ignores_lexical_match_and_preserves_tie_order(self):
        lines = [f"1.{i}. Условия." for i in range(1, 11)] + ["1.11. Гарантия.", "1.12. Оплата."]
        text = "\n".join(lines)
        key = "a" * 32
        # У «Гарантия» есть буквальное совпадение, но только «Оплата» близка вектору вопроса.
        question = "Гарантия деньги"
        hits = r.retrieve(key, question, clauses=segment_text(text))
        self.assertEqual([hit["clause_id"] for hit in hits], ["1.12"] + [f"1.{i}" for i in range(1, 10)])
        self.assertTrue(all(hit["text"] == text[hit["start"]:hit["end"]] for hit in hits))
        self.assertEqual(r.retrieve(key, question, limit=3), hits[:3])

    def test_dense_search_rejects_changed_query_model(self):
        key = "a" * 32
        r.ensure_index(key, segment_text("1.1. Условия договора."))
        with patch.object(self.model, "version", side_effect=["digest-a", "digest-b"]):
            with self.assertRaises(r.IndexUnavailable):
                r.retrieve(key, "Срок?")
        with patch.object(self.model, "encode", return_value=np.ones((1, 3))):
            with self.assertRaises(r.IndexUnavailable):
                r.retrieve(key, "Срок?")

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
