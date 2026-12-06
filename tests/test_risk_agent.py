import json
import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from backend import main, risk_agent as agent
from backend.segment import segment_text


TEXT = "1. Предмет договора\n1.1. Поставщик передаёт товар заказчику.\nПриложение № 1\nУсловия поставки."
CARD = {"groups": {"subject": {"facts": [{"attributes": {"kind": "Поставка товара"}}]}}}


class ScriptedModel:
    """Выбирает инструменты по сценарию. Граф, парсер, SQL и верификация настоящие."""

    def bind_tools(self, tools):
        return RunnableLambda(self.step)

    def with_structured_output(self, schema, method):
        return RunnableLambda(self.report)

    def step(self, messages):
        turn = sum(isinstance(m, AIMessage) for m in messages)
        if turn == 0:
            calls = [("search_clauses", {"query": "передаёт"}),
                     ("find_norms", {"contract_type": "Поставка"})]
        elif turn == 1:
            candidates = next(agent.tool_results(messages, "find_norms"))
            calls = [("get_clause", {"clause_id": "1.1"}), ("get_clause", {"clause_id": "app1"}),
                     ("get_norm", {"norm_id": candidates[0]})]
        else:
            return AIMessage(content="Доказательства собраны.")
        return AIMessage(content="", tool_calls=[{"id": f"{turn}_{i}", "name": name, "args": args}
                                                 for i, (name, args) in enumerate(calls)])

    def report(self, messages):
        refs = re.findall(r"^\[([^\]]+)\]", messages[-1].content, re.M)
        return agent.Verdict(finding="в изученных условиях признаки не выявлены", explanation="Тестовый вывод.",
                             clause_refs=["п.app1@0"], norm_refs=[next(r for r in refs if not r.startswith("п."))])



class RiskChecksTest(unittest.TestCase):
    def test_api_runs_all_checks_with_document_regime(self):
        with TemporaryDirectory() as tmp, patch.object(main, "TEXT_DIR", Path(tmp)), \
                patch.object(agent, "get_model", return_value=ScriptedModel()), \
                patch.object(main, "read_card", return_value=CARD), TestClient(main.app) as client:
            for digit, regime in (("4", "44-ФЗ"), ("2", "223-ФЗ")):
                doc_id = digit * 32
                path = Path(tmp, doc_id + ".txt")
                path.write_text(TEXT, encoding="utf-8")
                url = f"/documents/{doc_id}/risks"
                self.assertEqual(client.post(url).status_code, 422)
                path.with_suffix(".json").write_text(json.dumps({"procurement_regime": regime}))
                response = client.post(url)
                self.assertEqual(response.status_code, 200)
                checks = response.json()["checks"]
                self.assertEqual([r["risk_type"] for r in checks], list(agent.RISK_TASKS))
                for check in checks:
                    self.assertEqual(check["status"], "not_found", check)
                    source = check["sources"][0]
                    self.assertEqual(TEXT[source["start"]:source["end"]], source["quote"])
                    allowed = agent.query_norms("SELECT norm_id FROM risk_norm_map WHERE procurement_regime=? "
                                                "AND risk_name=? AND contract_type IN ('Поставка','Все')",
                                                (regime, check["risk_type"]))
                    self.assertIn({"norm_id": check["norms"][0]["norm_id"]}, allowed)

    def test_failed_check_does_not_skip_other_risks(self):
        class BadFirstQuote(ScriptedModel):
            def report(self, messages):
                verdict = super().report(messages)
                if messages[1].content.startswith("Односторонний отказ"):
                    verdict.clause_refs.append("п.нет@0")
                return verdict

        with patch.object(agent, "get_model", return_value=BadFirstQuote()):
            checks = agent.check_risks(segment_text(TEXT), "223-ФЗ", CARD)
        self.assertEqual([c["status"] for c in checks], ["insufficient", "not_found", "not_found"])

        self.assertTrue(checks[0]["sources"])
        self.assertTrue(checks[0]["norms"])

    def test_both_sources_reach_reporter_when_model_skips_tools(self):
        class EarlyStop(ScriptedModel):
            def step(self, messages):
                return AIMessage(content="Прошу предоставить договор")

            def report(self, messages):
                prompt = messages[-1].content
                assert TEXT.splitlines()[1] in prompt
                assert "Прошу предоставить договор" not in prompt
                refs = re.findall(r"^\[([^\]]+)\]", prompt, re.M)
                return agent.Verdict(finding="не хватает существенных сведений", explanation="Нужно уточнить условие.",
                                     clause_refs=[refs[0]], norm_refs=[refs[-1]])

        with patch.object(agent, "get_model", return_value=EarlyStop()):
            checks = agent.check_risks(segment_text(TEXT), "223-ФЗ")
        self.assertTrue(all(c["sources"] and c["norms"] for c in checks))

    def test_renewal_evidence_includes_indirect_condition_deep_in_appendix(self):
        phrase = "Если ни одна из сторон не заявит об отказе, договор действует еще один год."
        clauses = segment_text(TEXT + " Описание товара." * 180 + phrase)
        ctx = agent.RiskContext({c["id"]: c for c in clauses}, "Автопролонгация", "44-ФЗ", ())
        pages, _ = agent.initial_evidence(ctx)
        self.assertTrue(any(p["clause_id"] == "app1" and phrase in p["text"] for p in pages))

    def test_factual_finding_and_missing_evidence_are_distinct(self):
        catalog = {"п.12.1@0": {"clause_id": "12.1"}, "norm@0": {"norm_id": "norm"}}
        cases = [
            ("в изученных условиях признаки не выявлены", "not_found", None),
            ("выявлено неблагоприятное условие", "risk_found", None),
            ("источники противоречат друг другу", "insufficient", "conflict"),
            ("не хватает существенных сведений", "insufficient", "missing"),
        ]
        for finding, status, issue in cases:
            with self.subTest(finding=finding):
                verdict = agent.Verdict(finding=finding, explanation="Вывод", clause_refs=["п.12.1@0"], norm_refs=["norm@0"])
                result = agent.verified_result(verdict, catalog)
                self.assertEqual((result["status"], result["issue_kind"]), (status, issue))
                verdict.norm_refs = []
                if status != "insufficient":
                    self.assertEqual(agent.verified_result(verdict, catalog)["issue_kind"], "references")

    def test_loop_is_bounded_and_unlisted_norm_cannot_be_read(self):
        class LoopModel(ScriptedModel):
            def step(self, messages):
                self.reads = list(agent.tool_results(messages, "get_norm"))
                self.steps = getattr(self, "steps", 0) + 1
                return AIMessage(content="", tool_calls=[{"id": str(len(messages)), "name": "get_norm",
                                                          "args": {"norm_id": "gk2/523/1"}}])

            def report(self, messages):
                return agent.Verdict(finding="выявлено неблагоприятное условие", explanation="Пример.", clause_refs=[],
                                     norm_refs=["gk2/523/1@0"])

        model = LoopModel()
        with patch.object(agent, "get_model", return_value=model):
            checks = agent.check_risks(segment_text(TEXT), "44-ФЗ")
        self.assertEqual(model.reads, [None] * (agent.MAX_ROUNDS - 1))
        self.assertEqual(model.steps, 3 * agent.MAX_ROUNDS)
        self.assertEqual([c["status"] for c in checks], ["insufficient"] * 3)
