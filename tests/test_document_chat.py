import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from backend import document_chat as chat, main, retrieval
from backend.segment import segment_text
from tests.test_retrieval import FakeEmbedder


TEXT = "1.1. Оплата производится через десять дней.\n1.2. За просрочку начисляется пеня."


def select_parts(parts):
    return [{"part": int(i), "sources": list(map(int, part["sources"]))} for i, part in parts.items()]


class Model:
    def __init__(self, queries, invalid_first=False):
        self.queries = queries
        self.invalid_first = invalid_first
        self.reports = self.turns = 0

    def with_structured_output(self, schema, method):
        if schema is chat.SearchPlan:
            return RunnableLambda(lambda _: {"question": "Условия договора", "queries": self.queries})
        if schema is chat.Coverage:
            def audit(messages):
                data = json.loads(messages[-1].content)
                return {"covered": list(map(int, data["subquestions"])), "supported_parts": select_parts(data["parts"]),
                        "missing": []}
            return RunnableLambda(audit)
        def report(messages):
            self.reports += 1
            hits = json.loads(messages[-1].content)["fragments"]
            return {"complete": True, "parts": [{"text": h["text"], "fragments": [0 if self.invalid_first and self.reports == 1 else h["fragment"]]} for h in hits]}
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
            def with_structured_output(self, schema, method):
                if schema is chat.SearchPlan:
                    raise AssertionError("Для прямого вопроса о названии стороны план не требуется")
                return super().with_structured_output(schema, method)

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
        with patch.object(chat, "get_model", return_value=model):
            answer = chat.ask("a"*32, chat.ChatRequest(question="Когда оплатят?"), segment_text(TEXT))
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

            def with_structured_output(self, schema, method):
                if schema is chat.SearchPlan:
                    # Планировщик тоже может потерять часть исходного вопроса.
                    return RunnableLambda(lambda _: {"question": "Пеня заказчика?",
                                                     "queries": self.queries})
                if schema is chat.Coverage:
                    def grade(messages):
                        data = json.loads(messages[-1].content)
                        assert data["question"] == question
                        parts = data["parts"]
                        both = any("Поставщик платит" in p["text"] for p in parts.values())
                        return {"supported_parts": select_parts(parts), "covered": list(map(int, data["subquestions"])) if both else [1],
                                "missing": [] if both else [focused]}
                    return RunnableLambda(grade)

                def respond(messages):
                    data = json.loads(messages[-1].content)
                    assert data["question"] == question
                    # При повторе модель отвечает только о поставщике и снова пишет complete=true.
                    target = "9.9" if focused in data["missing"] else "9.4"
                    hits = [h for h in data["fragments"] if h["clause_id"] == target]
                    return {"complete": True, "parts": [{"text": h["text"], "fragments": [h["fragment"]]} for h in hits]}
                return RunnableLambda(respond)

        for queries in (["пеня заказчика"], ["пеня заказчика", "пеня поставщика"]):
            for available in (True, False):
                with self.subTest(queries=queries, available=available):
                    def lookup(_, query, **kwargs):
                        if query == focused and not available:
                            return []
                        c = clauses[1 if query == focused else 0]
                        return [dict(c, clause_id=c["id"])]
                    with patch.object(chat, "get_model", return_value=OneSided(queries)), \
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

            def with_structured_output(self, schema, method):
                if schema is chat.SearchPlan:
                    return super().with_structured_output(schema, method)

                def respond(messages):
                    data = json.loads(messages[-1].content)
                    if schema is chat.GroundedAnswer:
                        refs = {hit["clause_id"]: hit["fragment"] for hit in data["fragments"]}
                        if not data["missing"]:
                            claims = [(ownership, ["3.6"]), ("Оплата в течение семи рабочих дней.", ["6.2"])]
                        else:
                            claims = [("Поставка — в день передачи и подписания накладной.", ["3.5"]),
                                      (ownership, ["6.2", "6.4"]),
                                      ("Срок оплаты — семь рабочих дней с подписания документа о приемке.", ["6.4", "6.2"])]
                        return {"complete": bool(data["missing"]), "parts": [
                            {"text": text, "fragments": [refs[k] for k in keys]} for text, keys in claims]}
                    parts = data["parts"]
                    if len(parts) == 2:
                        return {"supported_parts": select_parts(parts), "covered": [2], "missing": [queries[0]]}
                    # Ложная ссылка и правильная цитата под одинаковым текстом поступили обе.
                    self_test.assertEqual(parts["2"]["text"], parts["4"]["text"])
                    return {"supported_parts": [{"part": 1, "sources": [1]}, {"part": 4, "sources": [1]},
                                                {"part": 3, "sources": [2]}], "covered": [1, 2, 3], "missing": []}
                return RunnableLambda(respond)

        self_test = self
        hits = [dict(c, clause_id=c["id"]) for c in clauses]
        with patch.object(chat, "get_model", return_value=Retry(queries)), patch.object(chat, "retrieve", return_value=hits):
            answer = chat.ask("a"*32, chat.ChatRequest(question=question), clauses)
        self.assertTrue(answer["complete"])
        self.assertEqual([[s["clause_id"] for s in part["sources"]] for part in answer["parts"]],
                         [["3.5"], ["3.6"], ["6.2"]])

    def test_ungrounded_claim_is_not_published(self):
        clauses = {c["id"]: c for c in segment_text(TEXT)}
        hit = dict(clause_id="1.1", section="", start=0, end=3, text="фальшивый текст")
        result = chat.grounded_answer(Model([]), "Что в договоре?", [hit], clauses)
        self.assertEqual(result, {"parts": [], "complete": False})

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

            def with_structured_output(self, schema, method):
                if schema is chat.GroundedAnswer:
                    return RunnableLambda(lambda _: {"complete": False, "parts": []})
                return super().with_structured_output(schema, method)

        def lookup(document_id, query, **kwargs):
            self.assertEqual(document_id, "a"*32)
            results = clauses[1:] if query == question else clauses[:1]
            return [dict(c, clause_id=c["id"]) for c in results]

        with patch.object(chat, "get_model", return_value=NoAnswer(topics)), patch.object(chat, "retrieve", side_effect=lookup):
            answer = chat.ask("a"*32, chat.ChatRequest(question=question), clauses)
        self.assertFalse(answer["complete"])
        self.assertFalse(answer["parts"])
        self.assertIn("модель", answer["notice"])
        self.assertTrue({"9.4", "9.9"} <= {s["clause_id"] for s in answer["related_sources"]})
        for s in answer["related_sources"]:
            self.assertEqual(s["quote"], text[s["start"]:s["end"]])

    def test_real_docx_upload_index_and_compound_question(self):
        file = Path("data/договора-исходные/КОНТРАКТ-533.docx")
        embedder = FakeEmbedder()
        model = Model(["п. 11.4", "п. 11.9"])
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
            response = client.post("/ask", json={"document_id": doc_id, "question": "Сравни пени заказчика и поставщика."})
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
            model.queries = ["срок оплаты заказчиком"]
            simple = client.post("/ask", json={"document_id": doc_id, "question": "Когда поступят деньги?"})
            self.assertEqual(simple.json()["route"], "single", simple.text)
            self.assertEqual(embedder.inputs[-1], "query: срок оплаты заказчиком")
            self.assertEqual(sum(q.startswith("passage: ") for q in embedder.inputs), indexed_count)
            self.assertEqual(client.post("/ask", json={"document_id":"e"*32, "question":"Привет"}).status_code, 404)
