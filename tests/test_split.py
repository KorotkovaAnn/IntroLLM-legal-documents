"""Проверка специализированных запросов и полноты отбора без сервера модели."""
import unittest
from unittest.mock import patch

from langchain_core.runnables import RunnableLambda

from backend.common import llm_client
from backend.fields import extractor as extraction
from backend.fields.field_tasks import task_contexts
from eval.fields.retrieval import check_plan
from eval.fields.scoring import retrieval_checks, evaluate_card


def clause(cid, text):
    return dict(id=cid, section=None, number=cid, text=text, start=0, end=len(text))


class SplitTests(unittest.TestCase):
    def test_jurisdiction_separates_court_and_follows_claim_reference(self):
        clauses = [
            clause("3.1", "Документы направляются через ЕИС."),
            clause("5.1", "До обращения в суд Сторона направляет претензию в порядке, установленном в п.3.1. "
                   "Спор подлежит рассмотрению в Арбитражном суде по месту нахождения истца."),
        ]
        _, membership = extraction.section_outline(clauses)
        plan = extraction.extraction_plan("jurisdiction", clauses, membership, set())
        _, facts, _, batches = extraction.prepare_extraction("jurisdiction", plan)
        self.assertEqual(facts[0]["attributes"]["rule"], "Арбитражный суд по месту нахождения истца")
        self.assertEqual(facts[0]["clause_id"], "5.1")
        self.assertEqual(len(batches), 1)
        self.assertEqual(batches[0][0], "pretrial")
        self.assertEqual(list(batches[0][2]), ["3.1", "5.1"])

    def test_multiple_or_negated_courts_defer_to_model(self):
        for texts in [
            ["Спор рассматривается в Арбитражном суде города Москвы.",
             "Спор передается в Арбитражный суд Тульской области."],
            ["Спор не рассматривается в Арбитражном суде города Москвы."],
        ]:
            clauses = [clause(str(i), text) for i, text in enumerate(texts)]
            _, membership = extraction.section_outline(clauses)
            plan = extraction.extraction_plan("jurisdiction", clauses, membership, set())
            _, facts, _, batches = extraction.prepare_extraction("jurisdiction", plan)
            self.assertFalse(facts)
            self.assertEqual(batches[0][0], "group")

    def test_jurisdiction_keeps_claim_procedure_when_router_misses_section(self):
        for title in ("РАЗРЕШЕНИЕ СПОРОВ", "Порядок разрешения споров",
                      "Порядок урегулирования споров", "Претензионный порядок"):
            with self.subTest(title=title):
                clauses = [
                    dict(clause("1.1", "Претензии к упаковке фиксируют в акте."), section="Приёмка"),
                    dict(clause("2.1", "Стороны ведут переговоры."), section=title),
                    dict(clause("2.2", "Ответ направляют в течение 10 дней."), section=title),
                    dict(clause("2.3", "Спор рассматривает арбитражный суд."), section=title),
                    clause("3.1", "Переписку направляют заказным письмом."),
                ]
                _, membership = extraction.section_outline(clauses)
                args = ("jurisdiction", clauses, membership, {membership["3.1"]})
                plan = extraction.extraction_plan(*args)
                self.assertEqual(len(plan), 1)
                self.assertEqual(list(plan[0][2]), ["2.1", "2.2", "2.3", "3.1"])

    def test_extraction_temperature_reaches_client(self):
        settings = {"LLM_BASE_URL": "http://localhost", "LLM_API_KEY": "unused", "LLM_MODEL": "test"}
        with patch.dict("os.environ", settings), patch.object(llm_client, "model_clients", return_value={}), \
                patch.object(llm_client, "ChatOpenAI") as client:
            llm_client.get_model(temperature=0.3)
            self.assertEqual(client.call_args.kwargs["temperature"], 0.3)
            llm_client.get_model()
            self.assertEqual(client.call_args.kwargs["temperature"], 0.0)

    def test_deadlines_have_distinct_contexts(self):
        clauses = [
            clause("1.1", "Контракт вступает в силу с даты заключения."),
            clause("2.1", "Срок оплаты 7 рабочих дней. Дата оплаты — дата списания."),
            clause("2.2", "Право собственности переходит с момента подписания акта."),
            clause("app1", "График поставки. 1 этап 01.02.2026 05.02.2026 20.03.2026"),
        ]
        tasks = {task: list(context) for task, _, context in task_contexts("deadlines", clauses, set())}
        self.assertEqual(tasks, {"validity": ["1.1"], "payment": ["2.1"],
                                 "acceptance": ["2.2"], "schedule": ["app1"]})

    def test_headers_children_and_references(self):
        clauses = [
            clause("2.1", "Заказчик вправе:"),
            clause("2.1.1", "Принять решение об одностороннем отказе по пункту 9.1:"),
            clause("2.1.1.1", "При просрочке более 5 дней."),
            clause("9.1", "Предварительная претензия не обязательна."),
        ]
        tasks = {t: list(c) for t, _, c in task_contexts("termination", clauses, set())}
        self.assertEqual(tasks, {"termination": [c["id"] for c in clauses]})

    def test_do_not_collapse_different_conditions(self):
        def fact(value, cid):
            return dict(attributes={"trigger": value}, sources=[dict(clause_id=cid)])
        bad = dict(fact("заявка", "1"), review_reason="нет цитаты")
        facts = extraction.merge_facts([bad, fact("заявка", "2"), fact("заявка", "3"), fact("акт", "4")])
        self.assertEqual(len(facts), 2)
        self.assertNotIn("review_reason", facts[0])
        self.assertEqual([s["clause_id"] for s in facts[0]["sources"]], ["2", "3"])

    def test_one_failed_request_keeps_other_facts_and_checks_local_quotes(self):
        clauses = [clause("1.1", "Срок оплаты 7 рабочих дней."),
                   clause("2.1", "Дата приёмки определяется по акту.")]

        def structured(schema, *, method):
            if isinstance(schema, dict):
                return RunnableLambda(lambda _: {key: [] for key in extraction.GROUPS})

            def invoke(prompt):
                if schema is not extraction.schema.Deadlines:
                    return schema.model_validate({"price": None} if schema is extraction.schema.Price else {"records": []})
                if "Категория только «Приёмка»" in prompt.messages[-1].content:
                    raise ValueError("invalid answer")
                attrs = dict(category="Оплата", action="Оплата", party="Заказчик", term="7 рабочих дней",
                             trigger=None, day_type="рабочие")
                return schema.model_validate({"records": [
                    dict(attrs, sources=[dict(clause_id="1.1", quote="7 рабочих дней")]),
                    dict(attrs, action="Дата оплаты", sources=[dict(clause_id="2.1", quote=clauses[1]["text"])])
                ]})
            return RunnableLambda(invoke)

        with patch.object(extraction, "get_model") as model:
            model.return_value.with_structured_output.side_effect = structured
            result = extraction.extract_fields(clauses)
        g = result["groups"]["deadlines"]
        self.assertEqual(g["status"], "partial")
        self.assertEqual(g["failed_tasks"], ["acceptance"])
        self.assertEqual(len(g["facts"]), 1)
        self.assertEqual(g["review_facts"][0]["review_reason"], "Цитата не найдена в указанном пункте.")
        self.assertEqual([r["candidate_ids"] for r in g["requests"]], [["2.1"], ["1.1"]])

    def test_retrieval_requires_one_complete_alternative_in_relevant_request(self):
        ev = {k: {"clause_id": k} for k in "abc"}
        row = dict(id="x", status="stated", attributes={"category": "Оплата"}, evidence_sets=[["a","b"],["c"]])
        queries = [dict(task="payment", candidate_ids=[k]) for k in "ab"]
        queries.append(dict(task="acceptance", candidate_ids=["a","b","c"]))
        self.assertEqual(retrieval_checks([row], queries, ev), {"x": []})
        queries.append(dict(task="payment", candidate_ids=["c"]))
        self.assertEqual(retrieval_checks([row], queries, ev), {"x": ["payment"]})
        self.assertEqual(retrieval_checks([dict(row, status="absent")], queries, ev), {})

    def test_offline_plan_counts_rules_and_model_requests_separately(self):
        text = "Аванс не предусмотрен."
        clauses = [clause("3.1", text), clause("3.2", "Срок оплаты 7 рабочих дней.")]
        doc = dict(annotated_groups=["deadlines"],
                   fields=[dict(id="a", group="deadlines", status="stated",
                                attributes={"category": "Оплата"}, evidence_sets=[["a"]])],
                   evidence={"a": dict(clause_id="3.1", start=0, end=len(text))})
        with patch("eval.fields.retrieval.segment_text", return_value=clauses), \
                patch("eval.fields.retrieval.read_card", return_value=None), \
                patch.object(extraction, "get_model", side_effect=AssertionError("Вызов модели")):
            groups, reused = check_plan(doc, text)
        self.assertFalse(reused)
        self.assertEqual(groups["deadlines"]["covered"], 1)
        self.assertEqual(groups["deadlines"]["requests"], 1)

    def test_legacy_and_missing_trace(self):
        row = dict(id="x", group="price", status="stated", attributes={"amount":"50 RUB"}, evidence_sets=[["a"]])
        doc = dict(fields=[row], annotated_groups=["price"], evidence={"a": {"clause_id":"2.2"}})
        group = dict(status="not_found", candidate_ids=["2.2"])
        card = {"groups":{"price":group}}
        scored = evaluate_card(doc, card, "")["price"]
        self.assertEqual(scored["retrieval"], {"retrieved":1, "retrieval_expected":1})
        self.assertEqual(scored["items"][0]["outcome"], "missing")
        self.assertEqual(scored["items"][0]["retrieved_by"], ["group"])
        group.pop("candidate_ids")
        self.assertNotIn("retrieval", evaluate_card(doc, card, "")["price"])


if __name__ == "__main__":
    unittest.main()
