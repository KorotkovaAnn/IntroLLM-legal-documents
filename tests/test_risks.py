"""Автономные проверки оценщика рисков, без запросов к модели."""
import json
import unittest
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from eval.common.io_utils import load
from eval.risk import runner as risks
from eval.risk.metrics import best_set, cites, metrics, norm_versions, score_document


@contextmanager
def missing_regime(doc_id):
    """Имитируем пропуск в разметке, не меняя настоящий режим закупки."""
    gold = json.loads(risks.GOLD.read_bytes())
    doc = next(d for d in gold["documents"] if d["id"] == doc_id)
    doc.update(procurement_regime=None, regime_status="unconfirmed")
    with patch.object(risks, "GOLD") as source:
        source.read_bytes.return_value = json.dumps(gold, ensure_ascii=False).encode()
        yield


class RiskMetricsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        gold = json.loads(risks.GOLD.read_bytes())
        cls.docs = gold["documents"]
        cls.summary = gold["summary"]
        cls.texts, cls.norms = risks.prepare(cls.docs, risks.ROOT / gold["source_dir"])

    def reference(self, doc):
        checks = []
        for risk in doc["risks"]:
            sources = [doc["evidence"][key] for key in risk["evidence_sets"][0]]
            norms = [dict(self.norms[k], quote=self.norms[k]["norm_text"]) for k in risk["norm_ids"]]
            checks.append(dict(risk_type=risk["risk_type"], status=risk["gold_label"],
                               sources=sources, norms=norms))
        return checks

    def score(self, doc, checks):
        return score_document(doc, dict(checks=checks), self.texts[doc["id"]], self.norms)

    def test_reference_round_trip_for_all_checks(self):
        rows = [r for d in self.docs for r in self.score(d, self.reference(d)[::-1])]
        stats = metrics(rows)
        labels = self.summary["risk_labels"]
        self.assertEqual(
            (stats["total"], stats["tp"], stats["tn"], stats["insufficient"]),
            (self.summary["risks"], labels["risk_found"], labels["not_found"], labels["insufficient"]),
        )
        for key in ("accuracy", "precision", "recall", "f1", "clause_coverage", "norm_coverage",
                    "correct_with_sources"):
            self.assertEqual(stats[key], 1, key)

    def test_abstention_on_positive_and_false_alarm(self):
        doc = self.docs[0]
        checks = self.reference(doc)
        checks[0].update(status="insufficient", issue_kind="missing")
        checks[1].update(status="risk_found")
        stats = metrics(self.score(doc, checks))
        self.assertEqual((stats["tp"], stats["fp"], stats["fn"], stats["tn"]), (1, 1, 1, 0))
        self.assertEqual(stats["accuracy"], 1 / 3)
        self.assertEqual(stats["precision"], .5)
        self.assertEqual(stats["recall"], .5)
        self.assertEqual(stats["f1"], .5)

    def test_technical_issue_cannot_match_insufficient_or_negative(self):
        doc = next(d for d in self.docs if d["id"] == "D08")
        checks = self.reference(doc)
        for check in checks:
            check.update(status="insufficient", issue_kind="technical")
        stats = metrics(self.score(doc, checks))
        self.assertEqual(stats["errors"], 3)
        self.assertEqual(stats["correct"], 0)
        self.assertEqual(stats["tn"], 0)
        self.assertEqual(stats["fn"], 1)
        self.assertIsNone(stats["precision"])
        self.assertEqual(stats["f1"], 0)
        checks[0].update(status="risk_found", issue_kind=None)
        self.assertEqual(metrics(self.score(doc, checks))["fp"], 0)

    def test_missing_and_duplicate_verdicts(self):
        doc = self.docs[0]
        a, b, _ = self.reference(doc)
        stats = metrics(self.score(doc, [a, a, b]))
        self.assertEqual((stats["errors"], stats["fn"], stats["tn"]), (2, 2, 1))
        self.assertIsNone(metrics([])["accuracy"])

    def test_alternatives_and_partial_sources(self):
        self.assertEqual(best_set([["a", "b"], ["c"]], {"c"})["missing"], [])
        doc = self.docs[0]
        checks = self.reference(doc)
        check = checks[0]
        check["available_sources"] = check["sources"] + check["norms"]
        check["sources"] = check["sources"][:1] * 2
        check["norms"] = []
        row = self.score(doc, checks)[0]
        self.assertEqual(row["clauses"]["coverage"], 1 / 6)
        self.assertEqual(row["norms"]["coverage"], 0)
        self.assertTrue(row["correct"])
        self.assertEqual(metrics([row])["correct_with_sources"], 0)

    def test_quotes_require_matching_coordinates_and_edition(self):
        ref = dict(start=2, end=5, clause_id="1")
        quote = dict(start=3, end=5, clause_id="1", quote="34")
        self.assertTrue(cites(quote, ref, "0123456"))
        for wrong in [dict(quote, quote="12"), dict(quote, clause_id="2"),
                      dict(quote, start=0, end=2, quote="01")]:
            self.assertFalse(cites(wrong, ref, "0123456"))
        norm = self.reference(self.docs[0])[0]["norms"][0]
        self.assertFalse(norm_versions([dict(norm, snapshot_date="другая версия")], self.norms))
        self.assertFalse(norm_versions([dict(norm, quote="фиктивный текст")], self.norms))

    def test_cli_skips_unknown_regime_then_resumes_and_scores_offline(self):
        with missing_regime("D07"), TemporaryDirectory() as tmp, patch.object(risks, "RESULTS", Path(tmp)), \
                patch.object(risks.risk_agent, "get_model") as model, \
                patch.object(risks.risk_agent, "check_risks") as agent, patch("builtins.print"):
            model.return_value.model_name = "mock"
            model.return_value.temperature = 0
            agent.side_effect = [self.reference(self.docs[0]), self.reference(self.docs[6])]
            first = risks.main(["--docs", "D01", "D07"])
            self.assertEqual(first["skipped_no_regime"], ["D07"])
            self.assertEqual((first["selected"], first["metrics"]["total"]), (6, 3))
            args = agent.call_args.args
            self.assertEqual(len(args), 2)
            self.assertEqual(args[0], risks.segment_text(self.texts["D01"]))
            self.assertEqual(args[1], "44-ФЗ")
            folder, = Path(tmp).iterdir()
            resume = ["--resume", str(folder)]
            final = risks.main(resume + ["--regime", "D07=223"])
            self.assertEqual(agent.call_count, 2)
            self.assertEqual(agent.call_args.args[1], "223-ФЗ")
            self.assertEqual(final["metrics"]["correct"], 6)
            model.reset_mock()
            self.assertEqual(risks.main(resume + ["--report-only"]), load(folder / "summary.json"))
            model.assert_not_called()
            self.assertEqual(agent.call_count, 2)
            with self.assertRaises(SystemExit), patch("sys.stderr"):
                risks.main(resume + ["--regime", "D07=44"])

    def test_stopped_run_is_pending_and_execution_error_is_counted(self):
        with missing_regime("D07"), TemporaryDirectory() as tmp, patch.object(risks, "RESULTS", Path(tmp)), \
                patch.object(risks.risk_agent, "get_model") as model, \
                patch.object(risks.risk_agent, "check_risks", side_effect=ValueError("test")) as agent, \
                patch("builtins.print"):
            model.return_value.model_name = "mock"
            model.return_value.temperature = 0
            risks.main(["--docs", "D07"])
            folder, = Path(tmp).iterdir()
            stop = folder / "STOP"
            stop.touch()
            resume = ["--resume", str(folder)]
            pending = risks.main(resume + ["--regime", "D07=44"])
            agent.assert_not_called()
            self.assertEqual(pending["pending"], ["D07"])
            self.assertIsNone(pending["metrics"]["accuracy"])
            stop.unlink()
            stats = risks.main(resume)["metrics"]
            self.assertEqual((stats["errors"], stats["correct"], stats["tn"]), (3, 0, 0))


if __name__ == "__main__":
    unittest.main()
