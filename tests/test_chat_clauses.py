"""Проверка черновиков и ссылок Classic на исходных договорах без запросов к моделям."""
import json
import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from backend.common.segment import segment_text
from backend.rag import document_chat as chat
from backend.rag.chat_clauses import clause_draft

from eval.common import GOLD, ROOT, load_document
from eval.rag.judge import valid_source
from eval.rag.metrics import matched


class ClauseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        gold = json.loads(GOLD.read_bytes())
        cls.docs = {d["id"]: d for d in gold["documents"][:2]}
        cls.clauses = {key: segment_text(load_document(doc, ROOT / gold["source_dir"]).text)
                       for key, doc in cls.docs.items()}

    def test_drafts_and_sources(self):
        for doc, n, terms in [
                ("D01", 1, ["1/300", "не уплаченная в срок сумма", "за вычетом"]),
                ("D01", 3, ["7 рабочих дней", "подписание заказчиком документа о приёмке"]),
                ("D01", 5, ["БИОПРЕПАРАТ", "ОКБ"]),
                ("D01", 8, ["не входит", "следующего за днём", "двадцати рабочих дней"]),
                ("D01", 10, ["по соглашению", "одностороннем отказе", "95"]),
                ("D01", 11, ["переговоров", "письменную претензию", "10 календарным дням", "Арбитражный суд"]),
                ("D02", 11, ["1/300", "не уплаченная в срок сумма", "пропорциональной фактически исполненному"])]:
            with self.subTest(doc=doc, question=n):
                q = self.docs[doc]["chat"][n-1]
                indexed = {c["id"]: c for c in self.clauses[doc]}
                hits = [dict(clause_id=cid) for cid in indexed]
                parts = clause_draft(q["question"], indexed, hits, chat.references(q["question"]))
                answer = " ".join(p["text"] for p in parts)
                for term in terms:
                    self.assertIn(term, answer)
                sources = [s for p in parts for s in p["sources"]]
                self.assertTrue(all(valid_source(s, indexed) for s in sources))
                for fact in q["required_claims"]:
                    self.assertTrue(matched(fact, self.docs[doc]["evidence"], sources))

    def test_ambiguous_or_unavailable_clauses_use_default_generation(self):
        indexed = {c["id"]: c for c in self.clauses["D02"]}
        q = "Как начисляются пени поставщику и заказчику?"
        hits = [dict(clause_id=cid) for cid in ["9.4", "9.17"]]
        self.assertFalse(clause_draft(q, indexed, hits, set()))
        hits.append(dict(clause_id="9.9"))
        self.assertFalse(clause_draft(q, indexed, hits, {"9.4"}))
        self.assertFalse(clause_draft("Пени за просрочку обеспечения поставщиком?", indexed, hits, set()))
        indexed["duplicate"] = dict(indexed["9.9"], id="duplicate")
        self.assertFalse(clause_draft(q, indexed, hits + [dict(clause_id="duplicate")], set()))

    def test_penalty_comparison_in_graph(self):
        class Model:
            def bind_tools(self, tools):
                return RunnableLambda(lambda _: AIMessage(content=""))

            def with_structured_output(self, schema, **options):
                if schema is chat.SearchPlan:
                    return RunnableLambda(lambda _: dict(complexity="complex", follow_up="", queries=[],
                        facts=["Какова ставка пени заказчика?", "База пени заказчика?",
                               "Какова ставка пени поставщика?", "База пени поставщика?"]))
                if not isinstance(schema, dict) or schema["title"] != "Coverage":
                    raise AssertionError("Неожиданный вызов модели")
                def verify(messages):
                    data = json.loads(messages[-1].content)
                    return dict(support={k: {"S1": True} for k in data["parts"]},
                                facts={"F1": "P1.1", "F2": "P1.2", "F3": "P2.1", "F4": "P2.2"})
                return RunnableLambda(verify)

        clauses = self.clauses["D02"]
        hits = [dict(c, clause_id=c["id"]) for c in clauses if c["id"] in {"9.4", "9.9", "9.17"}]
        diagnostics, trace = {}, []
        with patch.object(chat, "get_model", return_value=Model()), patch.object(chat, "retrieve", return_value=hits):
            request = chat.ChatRequest(question="Как начисляют пеню заказчику и поставщику при частичном исполнении этапа?")
            result = chat.ask("a"*32, request, clauses, diagnostics=diagnostics, trace=trace)
        self.assertTrue(result["complete"])
        self.assertEqual(len(result["parts"]), 2)
        self.assertEqual(diagnostics["assessments"][0]["method"], "clause_draft")
        self.assertEqual([s["clause_id"] for s in trace[0]], ["9.4", "9.9"])
