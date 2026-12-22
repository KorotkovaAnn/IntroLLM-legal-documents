import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from backend import main
from backend.common.segment import segment_text
from backend.rag import document_chat as chat, retrieval
from tests.test_retrieval import FakeEmbedder


TEXT = "1.1. Оплата производится через десять дней.\n1.2. За просрочку начисляется пеня."


def supported(parts):
    return {pid: {sid: True for sid in part["sources"]} for pid, part in parts.items()}


class Model:
    def __init__(self, queries, invalid_first=False, *, complexity="simple", follow_up="", facts=()):
        self.facts = list(facts)
        self.complexity = complexity
        self.follow_up = follow_up
        self.queries = queries
        self.invalid_first = invalid_first
        self.reports = self.turns = 0

    def with_structured_output(self, schema, method, *, strict=None):
        if schema is chat.SearchPlan:
            return RunnableLambda(lambda _: {"complexity": self.complexity, "follow_up": self.follow_up,
                                                 "queries": self.queries, "facts": self.facts})
        if isinstance(schema, dict) and schema["title"] == "Coverage":
            def audit(messages):
                data = json.loads(messages[-1].content)
                return {"support": supported(data["parts"]),
                        "facts": {fid: f"{pid}.1" for fid, pid in zip(data["facts"], data["parts"])}}
            return RunnableLambda(audit)
        def report(messages):
            self.reports += 1
            hits = json.loads(messages[-1].content)["fragments"]
            return {"parts": [{"text": h["text"], "fragments": [0 if self.invalid_first and self.reports == 1 else h["fragment"]]} for h in hits]}
        return RunnableLambda(report)

    def bind_tools(self, tools):
        assert {t.name for t in tools} == {"search_clauses", "get_clause"}
        def call(_):
            self.turns += 1
            return AIMessage(content="", tool_calls=[{"id": str(self.turns), "name": "get_clause",
                                                      "args": {"clause_id": "1.2"}}])
        return RunnableLambda(call)


class ChatTests(unittest.TestCase):
    def test_supplier_questions_read_the_open_document_even_after_a_help_reply(self):
        text = ("ООО «Медикал», именуемое в дальнейшем Поставщик, заключило договор.\n"
                "1.1. Поставщик доставляет товар партиями.")
        clauses = segment_text(text)
        history = [chat.ChatTurn(question="а кто поставщик?", answer=chat.HELP)]

        class NoPlanner(Model):
            def with_structured_output(self, schema, method, *, strict=None):
                if schema is chat.SearchPlan:
                    raise AssertionError("Для прямого вопроса о названии стороны план не требуется")
                return super().with_structured_output(schema, method, strict=strict)

        for question in ("а кто поставщик?", "кто является поставщиком по договору?"):
            with self.subTest(question=question), patch.object(chat, "get_model", return_value=NoPlanner([])), \
                    patch.object(chat, "retrieve", return_value=[]) as retrieve:
                answer = chat.ask("a"*32, chat.ChatRequest(question=question, history=history), clauses)
                self.assertEqual(answer["route"], "single")
                retrieve.assert_called_once_with("a"*32, question, clauses=clauses)
                src = answer["parts"][0]["sources"][0]
                self.assertEqual(src["clause_id"], "preamble")
                self.assertIn("ООО «Медикал»", text[src["start"]:src["end"]])

    def test_empty_plan_for_basic_fact_searches_original_question(self):
        question = "Какая цена?"
        clauses = segment_text("2.1. Цена договора составляет 100 рублей.")
        with patch.object(chat, "get_model", return_value=Model([])), patch.object(
            chat, "retrieve", return_value=[dict(clauses[0], clause_id="2.1")]
        ) as retrieve:
            answer = chat.ask("b"*32, chat.ChatRequest(question=question), clauses)
        self.assertEqual(answer["route"], "single")
        retrieve.assert_called_once_with("b"*32, question, clauses=clauses)
        self.assertIn("100 рублей", answer["parts"][0]["sources"][0]["quote"])

    def test_direct_and_single_exact(self):
        clauses = segment_text(TEXT)
        with patch.object(chat, "get_model", side_effect=AssertionError), patch.object(chat, "retrieve", side_effect=AssertionError):
            direct = chat.ask("a"*32, chat.ChatRequest(question="Что ты умеешь?"), clauses)
            self.assertEqual(direct["route"], "direct")
        with patch.object(chat, "get_model", return_value=Model(["условия"])), patch.object(chat, "retrieve", side_effect=AssertionError):
            answer = chat.ask("a"*32, chat.ChatRequest(question="Что в п. 1.1?"), clauses)
            self.assertEqual(answer["route"], "single")
            source = answer["parts"][0]["sources"][0]
            self.assertEqual(TEXT[source["start"]:source["end"]], source["quote"])

    def test_insufficient_single_enters_bounded_agent(self):
        model = Model(["п. 1.1"], invalid_first=True)
        clauses = segment_text(TEXT)
        with patch.object(chat, "get_model", return_value=model), patch.object(
            chat, "retrieve", return_value=[dict(clauses[0], clause_id="1.1")]
        ):
            answer = chat.ask("a"*32, chat.ChatRequest(question="Когда оплатят?"), clauses)
        self.assertEqual((model.turns, model.reports), (chat.MAX_ROUNDS, 2))
        self.assertEqual(answer["route"], "multi")
        self.assertEqual({p["sources"][0]["clause_id"] for p in answer["parts"]}, {"1.1", "1.2"})

    def test_one_sided_penalty_answer_is_researched_and_partial_results_are_preserved(self):
        question = ("Заказчик задержал оплату, а поставщик — поставку. Как в каждом случае рассчитывается пеня? "
                    "С какого дня она начисляется, какая ставка применяется и от какой суммы её считают?")
        text = ("9.4. Заказчик платит со следующего дня по 1/300 ставки от неоплаченной суммы.\n"
                "9.9. Поставщик платит со следующего дня по 1/300 ставки от цены за вычетом исполненного.")
        clauses = segment_text(text)
        focused = "С какого дня, по какой ставке и от какой суммы платит поставщик?"

        class OneSided(Model):
            def bind_tools(self, tools):
                return RunnableLambda(lambda _: AIMessage(content="Готово"))

            def with_structured_output(self, schema, method, *, strict=None):
                if schema is chat.SearchPlan:
                    return super().with_structured_output(schema, method, strict=strict)
                if isinstance(schema, dict) and schema["title"] == "Coverage":
                    def grade(messages):
                        data = json.loads(messages[-1].content)
                        assert data["question"] == question
                        parts = data["parts"]
                        return {"support": supported(parts),
                                "facts": {fid: next((sid for sid, text in data["sentences"].items()
                                                     if party in text), "")
                                          for fid, party in [("F1", "Заказчик"), ("F2", "Поставщик")]
                                          if fid in data["facts"]}}
                    return RunnableLambda(grade)

                def respond(messages):
                    data = json.loads(messages[-1].content)
                    assert data["question"] == question
                    # При повторе модель отвечает только о поставщике.
                    target = "9.9" if focused in data["missing"] else "9.4"
                    hits = [h for h in data["fragments"] if h["clause_id"] == target]
                    return {"parts": [{"text": h["text"], "fragments": [h["fragment"]]} for h in hits]}
                return RunnableLambda(respond)

        for queries in (["пеня заказчика"], ["пеня заказчика", "пеня поставщика"]):
            for available in (True, False):
                with self.subTest(queries=queries, available=available):
                    def lookup(_, query, **kwargs):
                        if query == focused and not available:
                            return []
                        c = clauses[1 if query == focused else 0]
                        return [dict(c, clause_id=c["id"])]
                    model = OneSided(queries, complexity="complex" if len(queries) > 1 else "simple",
                                     facts=["Пеня заказчика?", focused])
                    with patch.object(chat, "get_model", return_value=model), \
                            patch.object(chat, "retrieve", side_effect=lookup) as search:
                        answer = chat.ask("a"*32, chat.ChatRequest(question=question), clauses)
                    self.assertIn(focused, [call.args[1] for call in search.call_args_list])
                    self.assertEqual(answer["route"], "multi")
                    self.assertEqual(answer["complete"], available)
                    self.assertEqual({s["clause_id"] for part in answer["parts"] for s in part["sources"]},
                                     {"9.4", "9.9"} if available else {"9.4"})
                    self.assertEqual(focused in answer["notice"], not available)

    def test_retry_publishes_only_selected_facts_and_their_own_supporting_quotes(self):
        question = "Какова дата поставки, когда переходит право собственности и каков срок оплаты?"
        clauses = segment_text("3.5. Дата поставки — день передачи и подписания накладной.\n"
                               "3.6. Право собственности переходит при подписании документа о приемке.\n"
                               "6.2. Оплата производится в течение семи рабочих дней с даты подписания документа о приемке.\n"
                               "6.4. Заказчик удерживает неустойку при оплате.")
        queries = ["дата поставки", "переход права", "срок оплаты"]
        ownership = "Право собственности переходит при подписании документа о приемке."

        class Retry(Model):
            def bind_tools(self, tools):
                return RunnableLambda(lambda _: AIMessage(content="Готово"))

            def with_structured_output(self, schema, method, *, strict=None):
                if schema is chat.SearchPlan:
                    return super().with_structured_output(schema, method, strict=strict)

                def respond(messages):
                    data = json.loads(messages[-1].content)
                    if schema is chat.GroundedAnswer:
                        refs = {hit["clause_id"]: hit["fragment"] for hit in data["fragments"]}
                        if not data["missing"]:
                            claims = [(ownership, ["3.6"]), ("Оплата в течение семи рабочих дней.", ["6.2"])]
                        else:
                            claims = [("Поставка — в день передачи и подписания накладной.", ["3.5"]),
                                      (ownership, ["6.2", "6.4"]),
                                      ("Оплата в течение семи рабочих дней с подписания документа о приемке.", ["6.4", "6.2"])]
                        return {"parts": [
                            {"text": text, "fragments": [refs[k] for k in keys]} for text, keys in claims]}
                    parts = data["parts"]
                    if len(parts) == 2:
                        return {"support": supported(parts), "facts": {"F1": "", "F2": "P1.1", "F3": ""}}
                    # Проверенная цитата к праву собственности уже сохранена.
                    # Во втором черновике та же фраза с неверными цитатами.
                    self_test.assertEqual(parts["P2"]["text"], ownership)
                    self_test.assertEqual(parts["A1"]["text"], ownership)
                    self_test.assertEqual(parts["A1"]["sources"]["S1"]["clause_id"], "3.6")
                    self_test.assertEqual(set(data["facts"]), {"F1", "F2", "F3"})
                    return {"support": {"A1": {"S1": True}, "A2": {"S1": False},
                                        "P1": {"S1": True}, "P2": {"S1": False, "S2": False},
                                        "P3": {"S1": False, "S2": True}},
                            "facts": {"F1": "P1.1", "F2": "A1.1", "F3": "P3.1"}}
                return RunnableLambda(respond)

        self_test = self
        hits = [dict(c, clause_id=c["id"]) for c in clauses]
        with patch.object(chat, "get_model", return_value=Retry(queries, complexity="complex", facts=queries)), patch.object(chat, "retrieve", return_value=hits):
            answer = chat.ask("a"*32, chat.ChatRequest(question=question), clauses)
        self.assertTrue(answer["complete"])
        self.assertEqual([[s["clause_id"] for s in part["sources"]] for part in answer["parts"]],
                         [["3.5"], ["3.6"], ["6.2"]])

    def test_ungrounded_claim_is_not_published(self):
        clauses = {c["id"]: c for c in segment_text(TEXT)}
        hit = dict(clause_id="1.1", section="", start=0, end=3, text="фальшивый текст")
        result = chat.grounded_answer(Model([]), "Что в договоре?", [hit], clauses)
        self.assertEqual(result, [])

    def test_short_subqueries_do_not_hide_evidence_when_synthesis_fails(self):
        question = "Заказчик задержал оплату, а поставщик — поставку. Как рассчитывается пеня для каждого?"
        topics = ["Задержка оплаты Заказчиком", "Задержка поставки Поставщиком"]
        text = ("6.2. Заказчик оплачивает поставку по счету.\n"
                "9.4. Пеня за просрочку Заказчика исчисляется от неуплаченной суммы.\n"
                "9.9. Пеня за просрочку Поставщика исчисляется от цены за вычетом исполненного.")
        clauses = segment_text(text)

        class NoAnswer(Model):
            def bind_tools(self, tools):
                return RunnableLambda(lambda _: AIMessage(content="Готово"))

            def with_structured_output(self, schema, method, *, strict=None):
                if schema is chat.GroundedAnswer:
                    return RunnableLambda(lambda _: {"complete": False, "parts": []})
                return super().with_structured_output(schema, method, strict=strict)

        def lookup(document_id, query, **kwargs):
            self.assertEqual(document_id, "a"*32)
            results = clauses[1:] if query == question else clauses[:1]
            return [dict(c, clause_id=c["id"]) for c in results]

        with patch.object(chat, "get_model", return_value=NoAnswer(topics, complexity="complex")), patch.object(chat, "retrieve", side_effect=lookup):
            answer = chat.ask("a"*32, chat.ChatRequest(question=question), clauses)
        self.assertFalse(answer["complete"])
        self.assertFalse(answer["parts"])
        self.assertIn("модель", answer["notice"])
        self.assertTrue({"9.4", "9.9"} <= {s["clause_id"] for s in answer["related_sources"]})
        for s in answer["related_sources"]:
            self.assertEqual(s["quote"], text[s["start"]:s["end"]])

    def test_explicit_simple_keeps_original_despite_two_generated_queries(self):
        q = "Сколько стоит поставка и сколько в ней НДС?"
        model = Model(["Цена?", "Налог по п. 7.1?"], follow_up="Что в пункте 7.1?")
        clause = segment_text("2.2. Цена 100 руб., в том числе НДС 5 руб.")[0]
        diagnostics = {}
        with patch.object(chat, "get_model", return_value=model), patch.object(
            chat, "retrieve", return_value=[dict(clause, clause_id="2.2")]
        ) as search:
            answer = chat.ask("a"*32, chat.ChatRequest(question=q), [clause], diagnostics=diagnostics)
        search.assert_called_once_with("a"*32, q, clauses=[clause])
        self.assertEqual((model.turns, model.reports), (0, 1))
        self.assertEqual(diagnostics["initial_route"], "single")
        self.assertEqual(diagnostics["queries"], [q])
        self.assertTrue(answer["complete"])
        self.assertNotIn("complete", chat.GroundedAnswer.model_fields)

    def test_explicit_complex_keeps_agent_and_original_after_deduplication(self):
        q = "Сравни сроки оплаты и поставки."
        sub = "Сроки оплаты"
        model = Model([sub, sub, "Пункт 7.1", "Приложение № 3"], complexity="complex")
        clauses = segment_text(TEXT)
        diagnostics = {}
        with patch.object(chat, "get_model", return_value=model), patch.object(
            chat, "retrieve", return_value=[dict(clauses[0], clause_id="1.1")]
        ) as search:
            answer = chat.ask("a"*32, chat.ChatRequest(question=q), clauses, diagnostics=diagnostics)
        self.assertEqual([x.args[1] for x in search.call_args_list], [q, sub])
        self.assertEqual((diagnostics["initial_route"], answer["route"]), ("multi", "multi"))
        self.assertEqual(diagnostics["subquestions"], [q])
        self.assertGreater(model.turns, 0)
        self.assertTrue(answer["complete"])

    def test_follow_up_can_add_context_but_cannot_invent_a_reference(self):
        req = chat.ChatRequest(question="А у заказчика?", history=[
            chat.ChatTurn(question="Какая пеня у поставщика?", answer="Один процент.")])
        plan = chat.SearchPlan(complexity="simple", follow_up="Какова пеня у заказчика?", queries=[], facts=[])
        self.assertEqual(chat.plan_route(req, plan)["queries"], [plan.follow_up])
        plan.follow_up = "Что в пункте № 7.1?"
        self.assertEqual(chat.plan_route(req, plan)["queries"], [req.question])

    def test_echo_is_never_sent_for_verification(self):
        class Echo(Model):
            def with_structured_output(self, schema, method, *, strict=None):
                if isinstance(schema, dict) and schema["title"] == "Coverage":
                    raise AssertionError("Нет содержательных ответов")
                if isinstance(schema, dict) and schema["title"] == "EvidenceCheck":
                    return RunnableLambda(lambda _: {"T1": {"source": "E1", "text": "Когда производится оплата?"}})
                if schema is chat.GroundedAnswer:
                    return RunnableLambda(lambda _: {"parts": [
                        {"text": t, "fragments": [1]} for t in
                        ["Когда производится оплата?", "Каков срок?", "Сколько ждать:", "Ответ: Когда производится оплата"]
                    ]})
                return super().with_structured_output(schema, method, strict=strict)

        q = "Когда производится оплата?"
        clauses = segment_text(TEXT)
        diagnostics = {}
        with patch.object(chat, "get_model", return_value=Echo([])), patch.object(
            chat, "retrieve", return_value=[dict(clauses[0], clause_id="1.1")]
        ):
            answer = chat.ask("a"*32, chat.ChatRequest(question=q), clauses, diagnostics=diagnostics)
        self.assertFalse(answer["complete"])
        self.assertEqual(answer["parts"], [])
        self.assertEqual(len(diagnostics["assessments"][0]["rejected"]), 4)
        self.assertEqual(diagnostics["assessments"][1]["method"], "evidence_check")

    def test_retry_cannot_erase_confirmed_partial_answer(self):
        class Partial(Model):
            def bind_tools(self, tools):
                def agent(_):
                    if fail:
                        raise chat.IndexUnavailable("offline")
                    return AIMessage(content="Готово")
                return RunnableLambda(agent)

            def with_structured_output(self, schema, method, *, strict=None):
                if isinstance(schema, dict) and schema["title"] == "Coverage":
                    return RunnableLambda(lambda _: {"support": {"P1": {"S1": True}},
                                                     "facts": {"F1": "P1.1", "F2": ""}})
                if schema is chat.GroundedAnswer:
                    def generate(messages):
                        again = json.loads(messages[-1].content)["missing"]
                        return {"parts": [] if again else [{"text": "Оплата через десять дней.", "fragments": [1]}]}
                    return RunnableLambda(generate)
                return super().with_structured_output(schema, method, strict=strict)

        clauses = segment_text(TEXT)
        for fail in (True, False):
            diagnostics = {}
            with self.subTest(fail=fail), patch.object(chat, "get_model", return_value=Partial([], facts=["Какой срок?", "Какова ставка пени?"])), patch.object(
                chat, "retrieve", return_value=[dict(clauses[0], clause_id="1.1")]
            ):
                answer = chat.ask("a"*32, chat.ChatRequest(question="Какой срок и какая пеня?"),
                                  clauses, diagnostics=diagnostics)
            self.assertFalse(answer["complete"])
            self.assertEqual(answer["parts"][0]["sources"][0]["clause_id"], "1.1")
            self.assertIn("Какова ставка пени?", answer["notice"])
            self.assertEqual("retry_error" in diagnostics, fail)

    def test_real_docx_upload_index_and_compound_question(self):
        file = Path("data/договора-исходные/КОНТРАКТ-533.docx")
        embedder = FakeEmbedder()
        model = Model(["п. 11.4", "п. 11.9"], complexity="complex")
        with tempfile.TemporaryDirectory() as tmp, patch.object(main, "TEXT_DIR", Path(tmp)), \
                patch.object(retrieval, "DB", Path(tmp)/"rag.sqlite3"), \
                patch.object(retrieval.Embedder, "configured", return_value=embedder), \
                patch.object(chat, "get_model", return_value=model), TestClient(main.app) as client:
            response = client.post("/analyze", files={"file": (file.name, file.read_bytes())}, data={"procurement_regime": "44-ФЗ"})
            self.assertEqual(response.status_code, 200)
            document = response.json()
            self.assertFalse(document["index_notice"])
            self.assertGreater(len(embedder.inputs), 100)
            doc_id = document["document_id"]
            response = client.post("/ask", json={"document_id": doc_id, "question": "Сравни пени заказчика и поставщика по п. 11.4 и п. 11.9."})
            self.assertEqual(response.status_code, 200, response.text)
            answer = response.json()
            self.assertEqual(answer["route"], "multi")
            text = (Path(tmp)/(doc_id+".txt")).read_text()
            ids = set()
            for part in answer["parts"]:
                for s in part["sources"]:
                    ids.add(s["clause_id"])
                    self.assertEqual(text[s["start"]:s["end"]], s["quote"])
            self.assertTrue({"11.4", "11.9"} <= ids)
            indexed_count = sum(q.startswith("passage: ") for q in embedder.inputs)
            model.complexity = "simple"
            model.queries = ["срок оплаты заказчиком"]
            simple = client.post("/ask", json={"document_id": doc_id, "question": "Когда поступят деньги?"})
            self.assertEqual(simple.json()["route"], "single", simple.text)
            self.assertEqual(embedder.inputs[-1], "query: Когда поступят деньги?")
            self.assertEqual(sum(q.startswith("passage: ") for q in embedder.inputs), indexed_count)
            self.assertEqual(client.post("/ask", json={"document_id":"e"*32, "question":"Привет"}).status_code, 404)
