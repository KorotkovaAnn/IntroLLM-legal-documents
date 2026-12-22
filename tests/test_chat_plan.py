import unittest

from backend.rag.document_chat import ChatRequest, SearchPlan, plan_route


def plan(question, facts, queries=(), *, diag=None):
    proposed = SearchPlan(complexity="complex" if queries else "simple", follow_up="", queries=queries, facts=facts)
    return plan_route(ChatRequest(question=question), proposed, diagnostics=diag)


class PlanTests(unittest.TestCase):
    def test_scenario_replaced_by_requested_events(self):
        question = ("Товар получен вчера. Акт подписан сегодня. Когда состоялась поставка, "
                    "когда переходит право собственности и сколько времени на оплату?")
        premises = ["Товар был получен вчера.", "Акт подписан сегодня."]
        queries = ["Когда состоялась поставка?", "Когда переходит право собственности?",
                   "Сколько времени на оплату товара?"]
        diag = {}
        result = plan(question, premises, queries, diag=diag)
        self.assertEqual(list(result["facts"].values()), queries)
        self.assertEqual(diag["original_facts"], premises)
        self.assertEqual(result["question"], question)
        for targets in ([], ["Когда получил товар?", "Сколько времени на оплату?"]):
            recovered = plan(question, targets)
            self.assertEqual(len(recovered["facts"]), 3)
            self.assertIn("оплату", recovered["facts"]["F3"])

    def test_condition_is_not_a_fact_to_find(self):
        result = plan("Если работы завершены, какую дату считать датой приёмки?", ["Когда работы завершены?"])
        self.assertEqual(result["facts"], {"F1": "какую дату считать датой приёмки?"})
        self.assertEqual(result["route"], "single")
        # Условия в разных вопросах существенны, когда сравниваются случаи.
        queries = ["Когда приедет мастер, если заявка подана утром?",
                   "Когда приедет мастер, если заявка подана вечером?"]
        self.assertEqual(list(plan("Если заявка подана утром или вечером, когда приедет мастер?",
                                   queries)["facts"].values()), queries)

    def test_missing_comparison_and_independent_deadline(self):
        question = "Сравни пени за задержку ремонта и за опоздание с оплатой. Какой срок для требования?"
        result = plan(question, ["Какой срок для требования?"], ["Пени за ремонт?", "Пени за оплату?"])
        self.assertEqual(result["route"], "multi")
        self.assertIn("ремонт", result["facts"]["F1"])
        self.assertIn("оплат", result["facts"]["F2"])
        self.assertEqual(result["facts"]["F3"], "Какой срок для требования?")
        self.assertIn(result["facts"]["F3"], result["queries"])

    def test_pair_keeps_both_durations_and_the_condition(self):
        q = "Сколько времени на диагностику и на ремонт, если выявлен дефект?"
        result = plan(q, ["Вид услуги?"])
        self.assertEqual(len(result["facts"]), 2)
        self.assertIn("срок", result["facts"]["F1"])
        self.assertIn("на ремонт, если выявлен дефект", result["facts"]["F2"])
        self.assertEqual(result["route"], "multi")

    def test_same_penalty_rate_does_not_remove_either_basis(self):
        result = plan("Сравни пени у заказчика и подрядчика. Какие ставки и к какой сумме их применяют?",
                      ["Ставки сторон?"])
        for role in ["заказчика", "подрядчика"]:
            items = [q for q in result["facts"].values() if role in q]
            self.assertEqual(len(items), 2)
            self.assertTrue(any("ставка" in q for q in items))
            self.assertTrue(any("база" in q for q in items))

    def test_equal_periods_require_two_triggers(self):
        q = "В пункте два срока по 15 дней. С чего начинается каждый?"
        result = plan(q, ["Указаны два срока."])
        self.assertIn("первый срок", result["facts"]["F1"])
        self.assertIn("второй срок", result["facts"]["F2"])
        self.assertTrue(all("события" in f for f in result["facts"].values()))
