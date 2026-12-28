import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from backend.rag import document_chat

from eval.common.io_utils import load, save
from eval.rag import runner as rag
from eval.rag.judge import Checks, Correctness, FactCheck, Item, evaluate, valid_source
from eval.rag.metrics import covered, matched, question_only, report, score
from eval.rag.runner import generate
from tests.test_document_chat import Model
from tests.test_retrieval import FakeEmbedder


A = dict(clause_id="app", start=20, end=30)
B = dict(clause_id="1", start=60, end=74)
C = dict(clause_id="app", start=40, end=50)
EVIDENCE = {"a": A, "b": B, "c": C}
CLAIM = dict(id="x", claim="7 рабочих дней", evidence_sets=[["a", "b"], ["c"]])
QUESTION = dict(id="q", question="Каков срок?", history=[], forbidden_claims=["7 календарных"],
                required_claims=[CLAIM])
ANSWER = dict(parts=[dict(text="7 рабочих дней", sources=[dict(A, quote="0123456789")])])
ROW = dict(top6=[A, B], context=[[A], [B]], answer=ANSWER,
           judge=dict(facts=[True], contradiction=False, supported=[False]))


class RagTest(unittest.TestCase):
    def test_chat_and_final_report_use_all_ten_hits(self):
        text = "\n".join(f"1.{i}. Склад номер {i} находится в Тюмени." for i in range(1, 13))
        question = dict(QUESTION, question="Где находится склад?", kind="fact", answerability="full",
                        required_claims=[dict(id="f", evidence_sets=[["warehouse"]])])
        start = text.index("1.10.")
        doc = dict(id="D01", chat=[question], text_sha256="b" * 64,
                   evidence={"warehouse": dict(clause_id="1.10", start=start, end=start + 5)})
        with TemporaryDirectory() as tmp, patch("builtins.print"), \
                patch.object(rag, "load_document", return_value=SimpleNamespace(text=text, table_offsets=[])), \
                patch.object(rag.retrieval, "DB", Path(tmp) / "index.sqlite3"), \
                patch.object(rag.retrieval.Embedder, "configured", return_value=FakeEmbedder()), \
                patch.object(document_chat, "get_model", return_value=Model([])):
            folder = Path(tmp)
            rag.collect(folder, [doc], folder, workers=1, retrieval_only=False)
            row = load(folder / "q.json")
            self.assertNotIn("error", row)
            self.assertEqual(len(row["top10"]), 10)
            self.assertEqual(row["top6"], row["top10"][:6])
            self.assertEqual(row["context"][0], row["top10"])
            metrics = report(folder, [doc])["metrics"]
            self.assertEqual(metrics["Recall@6"], "0/1 (0.0%)")
            self.assertEqual(metrics["Recall@10"], "1/1 (100.0%)")
            self.assertEqual(metrics["Все факты в топ-10"], "1/1 (100.0%)")
            del row["top10"]
            save(folder / "q.json", row)
            self.assertNotIn("Recall@10", report(folder, [doc])["metrics"])

    def test_classic_version_is_checked_on_resume(self):
        with TemporaryDirectory() as tmp, patch.object(rag, "RESULTS", Path(tmp)), \
                patch.object(rag.retrieval.Embedder, "configured") as embedder, \
                patch.object(document_chat, "get_model") as model, patch.object(rag, "collect") as collect, \
                patch("eval.rag.metrics.report"), patch("eval.rag.judge.judge") as judge, patch("builtins.print"):
            embedder.return_value.model = "mock"
            embedder.return_value.version.return_value = "mock"
            model.return_value.model_name = "mock"
            with patch("sys.argv", ["eval.rag", "--limit", "2", "--workers", "3"]):
                rag.main()
            folder = collect.call_args.args[0]
            self.assertEqual(load(folder / "run.json")["classic_version"], rag.CLASSIC_VERSION)
            self.assertEqual(load(folder / "run.json")["generation"], "classic")
            self.assertEqual(load(folder / "run.json")["retrieval"], "dense")
            self.assertEqual(load(folder / "run.json")["top_k"], 10)
            self.assertEqual(len(judge.call_args.args[1]), 2)
            self.assertEqual(judge.call_args.args[2], 3)
            with patch("sys.argv", ["eval.rag", "--resume", str(folder)]):
                rag.main()
            self.assertEqual(collect.call_count, 2)
            meta = load(folder / "run.json")
            legacy = {key: value for key, value in meta.items() if key not in ("retrieval", "top_k")}
            save(folder / "run.json", legacy)
            with patch("sys.argv", ["eval.rag", "--resume", str(folder), "--retrieval-only"]), \
                    patch("sys.stderr"), self.assertRaises(SystemExit):
                rag.main()
            with patch("sys.argv", ["eval.rag", "--resume", str(folder), "--report-only"]):
                rag.main()
            self.assertEqual(load(folder / "run.json"), legacy)
            save(folder / "run.json", dict(meta, classic_version=rag.CLASSIC_VERSION - 1))
            with patch("sys.argv", ["eval.rag", "--resume", str(folder)]), patch("sys.stderr"), self.assertRaises(SystemExit):
                rag.main()
            self.assertEqual(collect.call_count, 2)

    def test_exact_coordinates_across_neighbouring_pieces(self):
        self.assertTrue(covered(A, [dict(A, start=23), dict(A, end=23)]))
        self.assertFalse(covered(A, [dict(A, start=24), dict(A, end=23)]))
        self.assertFalse(covered(A, [dict(A, clause_id="other"), C]))

    def test_or_of_complete_sets(self):
        self.assertTrue(matched(CLAIM, EVIDENCE, [A, B]))
        self.assertTrue(matched(CLAIM, EVIDENCE, [C]))
        self.assertFalse(matched(CLAIM, EVIDENCE, [A, A]))
        self.assertFalse(matched(dict(evidence_sets=[[]]), EVIDENCE, [A]))

    def test_context_must_have_joint_evidence_in_one_call(self):
        counts, info = score(ROW, QUESTION, EVIDENCE)
        self.assertEqual((counts["top6"], counts["context"]), (1, 0))
        self.assertEqual(info["context_missed"], ["x"])
        self.assertTrue(info["correct"])
        self.assertFalse(info["grounded"])

    def test_recovery_is_relative_to_the_full_initial_search(self):
        row = dict(ROW, top6=[A], top10=[A, B], context=[[A, B]])
        counts, info = score(row, QUESTION, EVIDENCE)
        self.assertEqual((counts["top6"], counts["top10"], counts["recovered"]), (0, 1, 0))
        self.assertEqual(info["top10_missed"], [])
        self.assertEqual(counts["top10_all"], 1)
        self.assertEqual(score(dict(row, context=[[A]]), QUESTION, EVIDENCE)[0]["lost"], 1)
        self.assertEqual(score(dict(ROW, top6=[A], context=[[A, B]]), QUESTION, EVIDENCE)[0]["recovered"], 1)

    def test_no_evidence_and_unexplained_refusal(self):
        q = dict(QUESTION, required_claims=[dict(CLAIM, evidence_sets=[])])
        row = dict(ROW, answer=dict(parts=[]), judge=dict(facts=[True], contradiction=False, supported=[]))
        counts, info = score(row, q, EVIDENCE)
        self.assertEqual((counts["searchable"], counts["expected"], counts["found"]), (0, 1, 0))
        self.assertFalse(info["correct"])
        self.assertEqual(counts["checked_parts"], 0)

    def test_missing_data_has_separate_metrics_without_giving_citation_credit(self):
        gap = dict(kind="not_found", text="Дата платежа не найдена.", sources=[])
        q = dict(QUESTION, answerability="partial", kind="partial",
                 required_claims=[CLAIM, dict(id="y", claim="Дата платежа не установлена.", evidence_sets=[])])
        row = dict(ROW, answer=dict(parts=[ANSWER["parts"][0], gap]),
                   judge=dict(facts=[True, True], contradiction=False, supported=[True, False]))
        counts, info = score(row, q, EVIDENCE)
        self.assertTrue(info["correct"])
        self.assertFalse(info["grounded"])
        self.assertEqual(info["scoped_gaps"], [2])
        self.assertEqual((counts["supported"], counts["checked_parts"]), (1, 2))
        self.assertEqual((counts["supported_statements"], counts["statements"]), (1, 1))
        negative = dict(q, answerability="none", id="n", required_claims=q["required_claims"][1:])
        refusal = dict(ROW, answer=dict(parts=[gap]), judge=dict(facts=[False], contradiction=False, supported=[False]))
        counts, info = score(refusal, negative, EVIDENCE)
        self.assertEqual(info["scoped_gaps"], [])
        self.assertEqual(counts["statements"], 1)
        self.assertEqual(score(row, dict(q, answerability="full"), EVIDENCE)[1]["scoped_gaps"], [])
        with TemporaryDirectory() as tmp, patch("builtins.print"):
            path = Path(tmp)
            save(path / "q.json", row)
            save(path / "n.json", refusal)
            metrics = report(path, [dict(id="D", chat=[q, negative], evidence=EVIDENCE)])["metrics"]
            self.assertEqual(metrics["Корректность при отсутствии данных"], "0/1 (0.0%)")
            self.assertEqual(metrics["Корректность при частичных данных"], "1/1 (100.0%)")
            self.assertEqual(metrics["Верно и подтверждено"], "0/2 (0.0%)")

    def test_errors_are_visible_and_pending_judges_are_not_verdicts(self):
        error, _ = score(dict(top6=[A], context=[], error="timeout"), QUESTION, EVIDENCE)
        self.assertEqual((error["evaluated"], error["correct"], error["errors"]), (1, 0, 1))
        row = dict(ROW, judge_error="invalid")
        del row["judge"]
        pending, _ = score(row, QUESTION, EVIDENCE)
        self.assertEqual((pending["evaluated"], pending["judge_errors"]), (0, 1))

    def test_contradiction_and_echo(self):
        row = dict(ROW, judge=dict(ROW["judge"], contradiction=True, supported=[True]))
        self.assertFalse(score(row, QUESTION, EVIDENCE)[1]["correct"])
        row.update(answer=dict(parts=[dict(text="Сколько дней?")]), judge=dict(row["judge"], contradiction=False))
        counts, _ = score(row, QUESTION, EVIDENCE)
        self.assertEqual((counts["correct"], counts["supported"], counts["only_questions"]), (0, 0, 1))
        self.assertFalse(question_only("7 рабочих дней.", "Сколько дней?"))

    def test_judge_inputs_are_separate_and_invalid_quote_cannot_pass(self):
        clauses = {"app": dict(start=20, text="0123456789")}
        self.assertTrue(valid_source(ANSWER["parts"][0]["sources"][0], clauses))
        yes = Item(reason="ok", ok=True)
        fact = FactCheck(reason="ok", evidence=["A1"], status="full")
        accuracy = Correctness(checks={"x": fact}, contradiction_evidence="", contradiction=False)
        with patch("eval.rag.judge.request", side_effect=[accuracy, Checks(checks=[yes])]) as call:
            verdict = evaluate(None, "model", QUESTION, ANSWER, {})
        self.assertNotIn("0123456789", str(call.call_args_list[0].args[3]))
        self.assertNotIn("required", str(call.call_args_list[1].args[3]))
        self.assertEqual(verdict["facts"], [True])
        self.assertEqual(verdict["supported"], [False])

    def test_generation_only_receives_user_input(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "q.json"
            save(path, {"id": "q", "top6": [A]})
            job = (path, QUESTION, [], "doc", ((0, 3, 5),))
            with patch.object(document_chat, "ask", return_value=ANSWER) as ask:
                generate(job)
                self.assertEqual(ask.call_args.kwargs["table_offsets"], ((0, 3, 5),))
                self.assertEqual(ask.call_args.args[1].model_dump(),
                                 {"question": QUESTION["question"], "history": []})
                self.assertEqual(load(path)["answer"], ANSWER)
                (path.parent / "STOP").touch()
                rag.run_batch([job], 1, path.parent)
                self.assertEqual(ask.call_count, 1)


if __name__ == "__main__":
    unittest.main()
