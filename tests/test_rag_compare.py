import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from backend.rag import document_chat, retrieval
from eval.common.io_utils import load, save
from eval.rag import compare, judge
from tests.test_document_chat import Model
from tests.test_retrieval import FakeEmbedder


class CompareTests(unittest.TestCase):
    def test_dense_and_rerank_share_candidates_but_keep_documents_separate(self):
        embedder = FakeEmbedder()
        indexes = {}
        for key in ("first", "second"):
            fragments = [(str(i), key, i, i + 1, f"{key}\n{i}") for i in range(20)]
            indexes[key] = (fragments, embedder.encode(["склад"] * 20))
        embedder.inputs.clear()
        reranker = Mock()
        reranker.rank.side_effect = lambda q, frags, candidates: candidates[::-1]
        search = compare.make_search(indexes, embedder, embedder.version(), reranker)
        a = search("first", "Где склад?", variant="dense_6")
        b = search("first", "Где склад?", variant="dense_10")
        self.assertEqual((len(a), len(b)), (6, 10))
        self.assertEqual(a, b[:6])
        reranker.rank.assert_not_called()
        c = search("first", "Где склад?", variant="rerank_6")
        self.assertEqual([h["text"] for h in c], [str(i) for i in range(17, 11, -1)])
        self.assertEqual(reranker.rank.call_args.args[2], list(range(18)))
        self.assertEqual(search("second", "Где склад?", variant="dense_6")[0]["section"], "second")
        self.assertEqual(embedder.inputs, ["query: Где склад?"] * 2)

    def test_cli_changes_actual_chat_context_and_resumes_only_failed_judge(self):
        text = "\n".join(f"1.{i}. Склад номер {i} находится в Тюмени." for i in range(1, 21))
        doc = SimpleNamespace(text=text, table_offsets=[])
        q = dict(id="Q", question="Где находится склад?", kind="fact", answerability="full",
                 history=[dict(question="Какая поставка?", answer="Первая.")],
                 required_claims=[dict(id="f", evidence_sets=[["a"]])])
        gold_doc = dict(id="D01", chat=[q], text_sha256="b" * 64,
                        evidence={"a": dict(clause_id="1.1", start=0, end=5)})
        model = Model([])
        model.model_name = "fake-chat"
        embedder = FakeEmbedder()
        reranker = Mock()
        reranker.rank.side_effect = lambda q, frags, ids: list(reversed(ids))
        settings = ("http://example.invalid/v1", "fake-judge", None)
        seen = []

        def evaluate(client, name, question, answer, clauses, **kwargs):
            seen.append(question["id"])
            if len(seen) == 2:
                raise RuntimeError("Временная ошибка проверки")
            return dict(facts=[len(seen) != 1], contradiction=False, supported=[True] * len(answer["parts"]))

        original_search, original_db = document_chat.retrieve, retrieval.DB
        with TemporaryDirectory() as tmp, patch("builtins.print"), \
                patch.multiple(compare, RESULTS=Path(tmp), GOLD=Path(tmp) / "gold.json"), \
                patch.object(compare, "load_document", return_value=doc), \
                patch.object(compare, "model_settings", return_value=settings), \
                patch.object(compare, "Reranker", return_value=reranker), \
                patch.object(retrieval.Embedder, "configured", return_value=embedder), \
                patch.object(document_chat, "get_model", return_value=model), \
                patch.object(document_chat, "ask", wraps=document_chat.ask) as ask, \
                patch.object(judge, "GOLD", compare.GOLD), patch.object(judge, "httpx"), \
                patch.object(judge, "load_document", return_value=doc), \
                patch.object(judge, "model_settings", return_value=settings), \
                patch.object(judge, "evaluate", side_effect=evaluate):
            save(compare.GOLD, dict(source_dir="test", documents=[gold_doc]))
            with patch.object(sys, "argv", ["compare", "--limit", "1", "--workers", "2", "--reranker-path", tmp]):
                compare.main()
            folder, = Path(tmp).glob("chat_compare_*")
            self.assertIs(document_chat.retrieve, original_search)
            self.assertEqual(retrieval.DB, original_db)
            self.assertEqual(ask.call_count, 3)
            self.assertTrue(all(call.args[1].history[0].answer == "Первая." for call in ask.call_args_list))
            for name, size in compare.VARIANTS.items():
                row = load(folder / name / "Q.json")
                self.assertNotIn("error", row)
                self.assertEqual(len(row["top6"]), 6)
                self.assertEqual(len(row["initial_hits"]), size)
                self.assertEqual(row["context"][0], row["initial_hits"])
                self.assertEqual(row["context"][0][0]["clause_id"], "1.18" if name == "rerank_6" else "1.1")
            self.assertFalse(load(folder / "summary.json")["complete"])
            with patch.object(sys, "argv", ["compare", "--resume", str(folder)]):
                compare.main()
            summary = load(folder / "summary.json")
            self.assertTrue(summary["complete"])
            self.assertEqual(ask.call_count, 3)
            self.assertEqual(len(seen), 4)
            self.assertEqual(summary["comparisons"]["dense_10_vs_dense_6"]["correct"]["gained"], ["Q"])
            self.assertEqual(summary["comparisons"]["rerank_6_vs_dense_10"]["correct"]["lost"], [])
            with patch.object(sys, "argv", ["compare", "--resume", str(folder), "--batch-size", "2"]), \
                    patch("sys.stderr"), self.assertRaises(SystemExit):
                compare.main()

    def test_search_is_restored_on_generation_failure(self):
        original = document_chat.retrieve
        with patch.object(compare.runner, "run_batch", side_effect=RuntimeError), self.assertRaises(RuntimeError):
            compare.generate(None, [], {}, Mock(), 1)
        self.assertIs(document_chat.retrieve, original)
