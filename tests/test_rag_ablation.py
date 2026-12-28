import math
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from backend.common.segment import segment_text
from backend.rag import retrieval
from eval.common.io_utils import load, save
from eval.rag import ablation
from eval.rag.metrics import score
from tests.test_retrieval import FakeEmbedder


class AblationTests(unittest.TestCase):
    def test_weighted_rrf_changes_order_and_respects_both_rankings(self):
        lexical, dense = [12, 19], list(range(18))
        self.assertEqual(ablation.rrf(lexical, dense, 0.8)[0], 12)
        self.assertEqual(ablation.rrf(lexical, dense, 0.9)[0], 0)
        self.assertEqual(ablation.rrf([], dense, 0.8), dense)
        self.assertEqual(ablation.rrf([1], [2]), [1, 2])

    def test_reranker_batches_in_order_and_breaks_ties_by_original_rank(self):
        torch, transformers = MagicMock(), MagicMock()
        torch.cuda.is_available.return_value = False
        torch.backends.mps.is_available.return_value = True
        with patch.dict(sys.modules, torch=torch, transformers=transformers):
            reranker = ablation.Reranker("auto", batch_size=2)
        transformers.AutoTokenizer.from_pretrained.assert_called_once_with(
            ablation.MODEL, revision=ablation.REVISION)
        self.assertEqual(reranker.device, "mps")
        scores = reranker.model.return_value.logits.flatten.return_value.float.return_value.cpu.return_value
        scores.tolist.side_effect = [[-1.0, 3.0], [3.0], [float("nan")]]
        fragments = [(str(i), "", i, i + 1, f"пункт {i}") for i in range(3)]
        self.assertEqual(reranker.rank("срок?", fragments, [2, 1, 0]), [1, 0, 2])
        first, second = reranker.tokenizer.call_args_list
        self.assertEqual(first.args, (["срок?", "срок?"], ["пункт 2", "пункт 1"]))
        self.assertEqual(second.args, (["срок?"], ["пункт 0"]))
        with self.assertRaisesRegex(ValueError, "оценка"):
            reranker.rank("срок?", fragments, [0])

    def test_local_reranker_never_falls_back_to_hub(self):
        transformers = MagicMock()
        with TemporaryDirectory() as tmp, patch.dict(sys.modules, torch=MagicMock(), transformers=transformers):
            folder = Path(tmp).resolve()
            with self.assertRaisesRegex(ValueError, "Папка реранкера"):
                ablation.Reranker("cpu", 2, folder / "missing")
            ablation.Reranker("cpu", 2, folder)
            transformers.AutoTokenizer.from_pretrained.assert_called_once_with(str(folder), local_files_only=True)
            transformers.AutoModelForSequenceClassification.from_pretrained.assert_called_once_with(
                str(folder), local_files_only=True, use_safetensors=True)

    def test_extended_reranks_two_separate_pools_once_each(self):
        bm25 = MagicMock()
        bm25.doc_freqs = [{}] * 16 + [{"срок": 1}] * 20
        bm25.get_scores.return_value = [1] * 36
        model = FakeEmbedder()
        fragments = [(str(i), "", i, i + 1, str(i)) for i in range(36)]
        matrix = model.encode(["срок"] * len(fragments))
        model.inputs.clear()
        reranker = MagicMock()
        reranker.rank.side_effect = lambda q, frags, candidates: candidates[::-1]
        results = ablation.search("срок", bm25, matrix, model, fragments=fragments, reranker=reranker)
        self.assertEqual(model.inputs, ["query: срок"])
        self.assertEqual(tuple(results), ablation.EXTENDED_METHODS)
        self.assertNotEqual(results["hybrid"][0][:18], results["dense"][0])
        self.assertEqual(reranker.rank.call_count, 2)
        for call, name in zip(reranker.rank.call_args_list, ("dense", "hybrid"), strict=True):
            pool = results[name][0][:18]
            self.assertEqual(call.args, ("срок", fragments, pool))
            self.assertEqual(results[name + "_rerank"][0], pool[::-1])
            self.assertGreaterEqual(results[name + "_rerank"][1], results[name][1])
        q = dict(id="Q", required_claims=[dict(id="x", evidence_sets=[["a"]])])
        row = ablation.evaluate(q, {"a": dict(clause_id="0", start=0, end=1)}, fragments, results)
        report = ablation.summarize([row], ablation.EXTENDED_METHODS)
        self.assertEqual(report["dense_rerank_vs_dense"]["lost"], 1)
        self.assertIn("hybrid_rerank_vs_hybrid", report)

    def test_dense_top_10_matches_application_and_reuses_one_query_vector(self):
        lines = [f"1.{i}. Оплата." if i <= 20 else f"1.{i}. Гарантия." for i in range(1, 41)]
        lines[14] += " Гарантия."
        lines[-1] = "1.40. Сроки."  # «Гарантия» в 20 из 40 пунктов, IDF равен нулю.
        clauses = segment_text("\n".join(lines))
        model = FakeEmbedder()
        doc_id = "a" * 32
        with TemporaryDirectory() as tmp, patch.object(retrieval, "DB", Path(tmp) / "index.sqlite3"), \
                patch.object(retrieval.Embedder, "configured", return_value=model):
            key = retrieval.ensure_index(doc_id, clauses, model)
            fragments, matrix = retrieval.load_index(retrieval.DB, key)
            bm25 = ablation.lexical_index(fragments)
            for question in ("Гарантия деньги", "Деньги", "Гарантия"):
                with self.subTest(question=question):
                    model.inputs.clear()
                    results = ablation.search(question, bm25, matrix, model)
                    self.assertEqual(model.inputs, ["query: " + question])
                    if question == "Деньги":
                        self.assertEqual(results["bm25"][0], [])
                    if question == "Гарантия деньги":
                        self.assertEqual(results["dense"][0], list(range(18)))
                        self.assertEqual(results["bm25"][0][0], 14)
                        self.assertEqual(results["hybrid"][0][0], 14)
                    expected = retrieval.retrieve(doc_id, question)
                    self.assertEqual([fragments[i][0] for i in results["dense"][0][:10]],
                                     [hit["clause_id"] for hit in expected])

    def test_full_sets_alternatives_and_partial_overlap_have_different_roles(self):
        fragments = [("app", "", 0, 10, ""), ("app", "", 9, 20, ""),
                     ("2", "", 20, 30, ""), ("3", "", 30, 40, "")]
        evidence = {"a": dict(clause_id="app", start=5, end=15),
                    "b": dict(clause_id="2", start=21, end=27),
                    "c": dict(clause_id="3", start=30, end=39)}
        q = dict(id="Q1", required_claims=[dict(id="x", evidence_sets=[["a", "b"], ["c"]]),
                                           dict(id="y", evidence_sets=[["a"]]),
                                           dict(id="z", evidence_sets=[[]])])
        results = dict(bm25=([0], 1), dense=([3], 2), hybrid=([0, 1, 2], 3))
        row = ablation.evaluate(q, evidence, fragments, results)
        self.assertEqual(row["searchable"], 2)
        self.assertEqual(row["bm25"]["rr_at_10"], 1)
        self.assertEqual(row["bm25"]["found"]["6"], [])
        self.assertEqual(row["dense"]["found"]["6"], ["x"])
        self.assertEqual(row["hybrid"]["found"]["1"], [])
        self.assertEqual(row["hybrid"]["found"]["3"], ["x", "y"])
        for name in ablation.METHODS:
            counts, _ = score({"top6": row[name]["hits"][:6]}, q, evidence)
            self.assertEqual(len(row[name]["found"]["6"]), counts["top6"])
        self.assertEqual(row["hybrid_vs_dense"], dict(gained=["y"], lost=[]))

    def test_rank_metrics_cutoffs_and_unanswerable_questions(self):
        fragments = [(str(i), "", i, i + 1, "") for i in range(11)]
        evidence = {"a": dict(clause_id="1", start=1, end=2)}
        q = dict(id="Q", required_claims=[dict(id="x", evidence_sets=[["a"]])])
        results = dict(bm25=([], 1), dense=(list(range(11)), 2),
                       hybrid=([0, 2, 3, 4, 5, 6, 1], 3))
        row = ablation.evaluate(q, evidence, fragments, results)
        empty = ablation.evaluate(dict(q, required_claims=[]), {}, fragments, results)
        summary = ablation.summarize([row, empty])
        self.assertEqual((summary["questions"], summary["searchable_questions"]), (2, 1))
        self.assertEqual(summary["dense"]["metrics"]["MRR@10"], 0.5)
        self.assertAlmostEqual(summary["dense"]["metrics"]["nDCG@6"], 1 / math.log2(3))
        self.assertEqual(summary["dense"]["metrics"]["Full Coverage@6"], 1)
        self.assertEqual(summary["hybrid"]["metrics"]["nDCG@6"], 0)
        self.assertEqual(summary["hybrid"]["metrics"]["Recall@10"], 1)
        self.assertEqual(summary["hybrid_vs_dense"], dict(gained=0, lost=1, recall_at_6_delta_pp=-100))
        self.assertIsNone(ablation.summarize([empty])["bm25"]["metrics"]["Recall@6"])

    def test_cli_writes_separate_reports_and_restores_db(self):
        model = FakeEmbedder()
        original = retrieval.DB
        q = dict(id="Q", question="Оплата", required_claims=[dict(id="x", evidence_sets=[["a"]])])
        doc = dict(id="D01", chat=[q], text_sha256="b" * 64,
                   evidence={"a": dict(clause_id="1.1", start=5, end=11)})
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            save(root / "test.json", dict(documents=[doc], source_dir="test"))
            with patch.multiple(ablation, GOLD=root / "test.json", RESULTS=root), \
                    patch.object(ablation, "load_document", return_value=SimpleNamespace(text="1.1. Оплата.")), \
                    patch.object(retrieval.Embedder, "configured", return_value=model), \
                    patch("sys.argv", ["eval.rag.ablation", "--limit", "1"]), patch("builtins.print"):
                ablation.main()
            self.assertEqual(retrieval.DB, original)
            folder, = root.glob("ablation_*")
            self.assertTrue((folder / "index.sqlite3").exists())
            self.assertEqual(load(folder / "run.json")["docs"], ["D01"])
            self.assertEqual(load(folder / "D01.json")[0]["id"], "Q")
            summary = load(folder / "summary.json")
            for name in ablation.METHODS:
                self.assertEqual(summary[name]["metrics"]["Recall@6"], 1)
            self.assertEqual(summary["by_document"]["D01"]["questions"], 1)

    def test_extended_cli_copies_compatible_index_without_touching_original(self):
        model = FakeEmbedder()
        q = dict(id="Q", question="Платёж", required_claims=[])
        doc = dict(id="D01", chat=[q], text_sha256="b" * 64, evidence={})
        reranker = SimpleNamespace(device="mps", rank=lambda q, frags, ids: list(ids))
        with TemporaryDirectory() as tmp, patch("builtins.print"), \
                patch.multiple(ablation, GOLD=Path(tmp) / "gold.json", RESULTS=Path(tmp)), \
                patch.object(ablation, "load_document", return_value=SimpleNamespace(text="1.1. Оплата.")), \
                patch.object(retrieval.Embedder, "configured", return_value=model), \
                patch.object(ablation, "Reranker", return_value=reranker) as factory:
            save(ablation.GOLD, dict(documents=[doc], source_dir="test"))
            with patch("sys.argv", ["eval.rag.ablation"]):
                ablation.main()
            factory.assert_not_called()
            original, = Path(tmp).glob("ablation_*")
            snapshot = {p.name: p.read_bytes() for p in original.iterdir()}
            model.inputs.clear()
            with patch("sys.argv", ["eval.rag.ablation", "--extended", "--limit", "1", "--reranker-path", tmp]):
                ablation.main()
            factory.assert_called_once_with("auto", 8, Path(tmp).resolve())
            self.assertEqual(model.inputs, ["query: Платёж"])
            self.assertEqual(snapshot, {p.name: p.read_bytes() for p in original.iterdir()})
            folder, = set(Path(tmp).glob("ablation_*")) - {original}
            config = load(folder / "run.json")
            self.assertEqual(config["reranker"], str(Path(tmp).resolve()))
            self.assertIsNone(config["reranker_revision"])
            self.assertEqual(config["index_from"], original.name)
            self.assertEqual(config["dense_weights"], {"rrf80": 0.8, "rrf90": 0.9})
            report = load(folder / "summary.json")
            self.assertTrue(all(name in report for name in ablation.EXTENDED_METHODS))
            self.assertIsNone(ablation.copy_index(folder, dict(config, version="different-model")))
