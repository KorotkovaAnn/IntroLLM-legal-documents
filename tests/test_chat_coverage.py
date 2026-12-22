import json
import unittest
from unittest.mock import Mock, patch

from langchain_core.runnables import RunnableLambda

from backend.common.segment import segment_text
from backend.rag import document_chat as chat
from backend.rag.chat_coverage import _contains, review_answer
from tests.test_document_chat import Model, supported


QUESTION = "Сколько стоит поставка и сколько в этой сумме НДС?"
FACTS = {"F1": "Какова стоимость поставки?", "F2": "Сколько в ней НДС?"}
QUOTE = {"clause_id": "2.1", "quote": "Цена 120 рублей, включая НДС 20 рублей."}
PRICE = {"text": "Цена 120 рублей.", "sources": [QUOTE]}
TAX = {"text": "НДС 20 рублей.", "sources": [QUOTE]}


def review(draft, support, facts, *, prior=None, diagnostics=None):
    prior = prior or {"answer": {"parts": []}, "covered": {}}
    model = Mock()
    model.with_structured_output.return_value.invoke.return_value = {"support": support, "facts": facts}
    return review_answer(model, QUESTION, QUESTION, FACTS, draft, prior["answer"]["parts"],
                         prior["covered"], diagnostics)


class CoverageTests(unittest.TestCase):
    def test_clause_labels_are_not_proof_of_deadlines(self):
        question = "Каков срок для требования заказчику?"
        model = Mock()
        for text, expected in [
                ("Подтверждающие отрывки: 6.5, 5.", "invalid_sentence"),
                ("См. пункт 7.3.", "invalid_sentence"),
                ("Условие приведено в п. 7.3.", "missing_duration"),
                ("Пеня составляет 1/300 ключевой ставки за каждый день просрочки.", "missing_duration"),
                ("Пункт 7.3 устанавливает срок в 12 рабочих дней.", None)]:
            with self.subTest(text=text):
                diag = {}
                model.with_structured_output.return_value.invoke.return_value = {
                    "support": {"P1": {"S1": True}}, "facts": {"F1": "P1.1"}}
                result = review_answer(model, question, question, {"F1": question},
                                       [dict(PRICE, text=text)], [], {}, diag)
                self.assertEqual(diag["unresolved"].get("F1"), expected)
                self.assertEqual(result["answer"]["complete"], expected is None)

    def test_debit_cannot_prove_actual_receipt_even_if_support_says_yes(self):
        debit = "Датой оплаты считается день списания средств со счёта заказчика."
        receipt = "Поставщик фактически увидел деньги в день списания."
        parts = [dict(text=t, sources=[dict(QUOTE, quote=debit)]) for t in (debit, receipt)]
        facts = {"F1": "Дата оплаты?", "F2": "Когда поставщик фактически получил деньги?"}
        model = Mock()
        model.with_structured_output.return_value.invoke.return_value = {
            "support": {"P1": {"S1": True}, "P2": {"S1": True}}, "facts": {"F1": "P1.1", "F2": "P2.1"}}
        diag = {}
        result = review_answer(model, QUESTION, QUESTION, facts, parts, [], {}, diag)
        self.assertEqual(result["answer"]["parts"], parts[:1])
        self.assertEqual(result["missing"], [facts["F2"]])
        self.assertEqual(diag["unsupported_receipt"], ["P2"])
        parts[1]["sources"][0]["quote"] = debit + " " + receipt
        self.assertTrue(review_answer(model, QUESTION, QUESTION, facts, parts, [], {})["answer"]["complete"])

    def test_receipt_recovery_preserves_rule_and_names_only_the_real_gap(self):
        debit = "Датой оплаты считается день списания со счёта заказчика."
        clause = segment_text("3.2. " + debit)[0]
        question = "Как определяют дату оплаты и когда поставщик фактически получил деньги?"
        asked = ["Как определяется дата оплаты?", "Когда поставщик фактически получил деньги?"]
        targets = []

        class Payment(Model):
            def with_structured_output(self, schema, method, *, strict=None):
                if schema is chat.GroundedAnswer:
                    return RunnableLambda(lambda _: {"parts": [
                        dict(text=debit, fragments=[1]),
                        dict(text="Поставщик получил деньги в день списания.", fragments=[1])]})
                if isinstance(schema, dict) and schema["title"] == "Coverage":
                    return RunnableLambda(lambda _: {"support": {"P1": {"S1": True}, "P2": {"S1": True}},
                                                     "facts": {"F1": "P1.1", "F2": "P2.1"}})
                if isinstance(schema, dict) and schema["title"] == "EvidenceCheck":
                    def check(messages):
                        targets.append(json.loads(messages[-1].content)["targets"])
                        return {"T1": {"source": "absent", "text": ""}}
                    return RunnableLambda(check)
                return super().with_structured_output(schema, method, strict=strict)

        diag = {}
        with patch.object(chat, "get_model", return_value=Payment([], facts=asked)), patch.object(
            chat, "retrieve", return_value=[dict(clause, clause_id="3.2")]
        ):
            result = chat.ask("a"*32, chat.ChatRequest(question=question), [clause], diagnostics=diag)
        self.assertEqual(targets, [{"T1": asked[1]}])
        self.assertFalse(result["complete"])
        self.assertEqual(result["parts"][0]["text"], debit)
        self.assertEqual(result["parts"][1]["kind"], "not_found")
        self.assertEqual(diag["assessments"][-1]["scoped_absence"], [asked[1]])

    def test_distinct_events_must_match_their_own_deadlines(self):
        facts = {"F1": "Есть ли условие, связанное со сроком в 10 дней?",
                 "F2": "Есть ли условие, связанное со сроком в 30 дней?"}
        parts = [dict(PRICE, text="Предупредить за 10 рабочих дней."),
                 dict(PRICE, text="Направить уведомление о расторжении за 10 дней.")]
        model = Mock()
        model.with_structured_output.return_value.invoke.return_value = {
            "support": {"P1": {"S1": True}, "P2": {"S1": True}}, "facts": {"F1": "P1.1", "F2": "P2.1"}}
        self.assertEqual(review_answer(model, QUESTION, QUESTION, facts, parts, [], {})["missing"], [facts["F2"]])
        parts[1]["text"] = "Направить уведомление за 30 календарных дней."
        self.assertTrue(review_answer(model, QUESTION, QUESTION, facts, parts, [], {})["answer"]["complete"])

    def test_court_and_deadline_have_distinct_values_in_one_sentence(self):
        facts = {"F1": "Когда можно передать спор?", "F2": "В какой суд передать спор?"}
        model = Mock()
        model.with_structured_output.return_value.invoke.return_value = {
            "support": {"P1": {"S1": True}}, "facts": {"F1": "P1.1", "F2": "P1.1"}}
        for text, ok in [("Через 10 дней можно обратиться в Арбитражный суд области.", True),
                         ("Через 10 дней можно передать спор.", False)]:
            result = review_answer(model, QUESTION, QUESTION, facts, [dict(PRICE, text=text)], [], {})
            self.assertEqual(result["answer"]["complete"], ok)

    def test_selects_sentences_only_from_supported_surviving_parts(self):
        diag = {}
        decisions = {"F1": "P1.1", "F2": "P2.1"}
        valid = {"P1": {"S1": True}, "P2": {"S1": True}}
        result = review([PRICE, TAX], valid, decisions, diagnostics=diag)
        self.assertTrue(result["answer"]["complete"])
        self.assertEqual(diag["sentences"], {"P1.1": PRICE["text"], "P2.1": TAX["text"]})
        self.assertEqual(diag["covered"], {"F1": "цена 120 рублей", "F2": "ндс 20 рублей"})
        result = review([PRICE, TAX], dict(valid, P2={"S1": False}), decisions, diagnostics=diag)
        self.assertFalse(result["answer"]["complete"])
        self.assertEqual(diag["unresolved"], {"F2": "unconfirmed_part"})
        review([PRICE, TAX], valid, dict(decisions, F2="P2.4"), diagnostics=diag)
        self.assertEqual(diag["unresolved"], {"F2": "invalid_sentence"})
        # После удаления дубля ссылка на удалённое утверждение не переносится на оставшееся.
        other = dict(PRICE, sources=[dict(QUOTE, clause_id="3.1")])
        review([PRICE, other], valid, decisions, diagnostics=diag)
        self.assertEqual(diag["unresolved"], {"F2": "unconfirmed_part"})

    def test_sentence_can_express_distinct_parameters_but_not_invent_a_second_amount(self):
        ids = {"F1": "P1.1", "F2": "P1.1"}
        support = {"P1": {"S1": True}}
        both = review([dict(PRICE, text=QUOTE["quote"])], support, ids)
        self.assertTrue(both["answer"]["complete"])
        only_price = review([dict(PRICE, text="Цена 120 рублей, включая НДС.")], support, ids)
        self.assertEqual(only_price["missing"], [FACTS["F2"]])

    def test_wrong_role_partial_procedure_and_clause_number_are_not_answers(self):
        cases = [
            ("Кто поставщик?", "Поставщик обязан поставить товар.", "missing_name"),
            ("Ставка пени у заказчика?", "Пеня для поставщика — 1/300 ставки.", "wrong_party"),
            ("Какой срок оплаты?", "Пункт 9.4 регулирует оплату.", "missing_duration"),
            ("Что сделать до обращения в суд?", "Направить претензию.", "missing_action"),
        ]
        for fact, text, error in cases:
            with self.subTest(fact=fact):
                diag = {}
                model = Mock()
                model.with_structured_output.return_value.invoke.return_value = {
                    "support": {"P1": {"S1": True}}, "facts": {"F1": "P1.1"}}
                draft = [dict(text=text, sources=[dict(QUOTE, quote="Провести переговоры и направить претензию.")])]
                result = review_answer(model, fact, fact, {"F1": fact}, draft, [], {}, diag)
                self.assertFalse(result["answer"]["complete"])
                self.assertEqual(diag["unresolved"], {"F1": error})

    def test_same_rate_for_two_named_parties(self):
        facts = {"F1": "Ставка пени заказчика?", "F2": "Ставка пени поставщика?"}
        parts = [dict(PRICE, text=f"Пеня для {role} — 1/300 ставки.") for role in ("заказчика", "поставщика")]
        model = Mock()
        model.with_structured_output.return_value.invoke.return_value = {
            "support": {pid: {"S1": True} for pid in ("P1", "P2")},
            "facts": {"F1": "P1.1", "F2": "P2.1"}}
        result = review_answer(model, QUESTION, QUESTION, facts, parts, [], {})
        self.assertTrue(result["answer"]["complete"])
        options = model.with_structured_output.call_args.args[0]["properties"]["facts"]["properties"]["F1"]
        self.assertEqual(options["enum"], ["", "P1.1", "P2.1"])

    def test_one_date_for_explicitly_combined_acceptance_and_payment(self):
        facts = {"F1": "Когда завершить приёмку?", "F2": "Когда завершить оплату?"}
        model = Mock()
        model.with_structured_output.return_value.invoke.return_value = {
            "support": {"P1": {"S1": True}}, "facts": {"F1": "P1.1", "F2": "P1.1"}}
        for condition, expected in [("с приёмкой и оплатой", True), ("с приёмкой", False)]:
            parts = [dict(PRICE, text=f"Срок завершения этапа {condition} — 13.11.2026.")]
            result = review_answer(model, QUESTION, QUESTION, facts, parts, [], {})
            self.assertEqual(result["answer"]["complete"], expected)

    def test_heading_retry_switches_to_source_selection(self):
        clause = segment_text("2.1. Цена договора составляет 120 рублей.")[0]
        question = "Сколько стоит поставка?"
        class Heading(Model):
            def with_structured_output(self, schema, method, *, strict=None):
                if schema is chat.GroundedAnswer:
                    self.reports += 1
                    return RunnableLambda(lambda _: {"parts": [dict(text="Стоимость поставки:", fragments=[1])]})
                if isinstance(schema, dict) and schema["title"] == "EvidenceCheck":
                    return RunnableLambda(lambda _: {"T1": {"source": "E1", "text": "Цена договора — 120 рублей."}})
                if isinstance(schema, dict) and schema["title"] == "Coverage":
                    return RunnableLambda(lambda _: {"support": {"P1": {"S1": True}}, "facts": {"F1": "P1.1"}})
                return super().with_structured_output(schema, method, strict=strict)

        model, diag = Heading([]), {}
        with patch.object(chat, "get_model", return_value=model), patch.object(
            chat, "retrieve", return_value=[dict(clause, clause_id="2.1")]
        ):
            result = chat.ask("a"*32, chat.ChatRequest(question=question), [clause], diagnostics=diag)
        self.assertEqual(model.reports, 1)
        self.assertTrue(result["complete"])
        self.assertEqual(diag["assessments"][1]["method"], "evidence_check")
        self.assertEqual(result["parts"][0]["sources"][0]["quote"], clause["text"])

    def test_actual_payment_gap_is_distinct_from_payment_rule(self):
        model = Mock()
        model.with_structured_output.return_value.invoke.return_value = {"T1": {"source": "absent", "text": ""}}
        clause = segment_text("2.1. Оплатой считается списание средств.")[0]
        diag = {}
        missing = ["Когда фактически поступили деньги?"]
        draft = chat.grounded_answer(model, missing[0], [dict(clause, clause_id="2.1")], {"2.1": clause},
                                     missing=missing, previous=[dict(text=clause["text"])], assessment=diag)
        self.assertEqual(draft, [])
        self.assertEqual(diag["absent"], missing)
        self.assertEqual(diag["method"], "evidence_check")

    def test_free_text_cannot_replace_sentence_id(self):
        for text in ("120 рублей", PRICE["text"], "P1", "F1"):
            with self.subTest(text=text):
                diag = {}
                result = review([PRICE], {"P1": {"S1": True}}, {"F1": text}, diagnostics=diag)
                self.assertEqual(diag["unresolved"]["F1"], "invalid_sentence")
                self.assertFalse(result["covered"])

    def test_merge_recognizes_equivalent_values_but_not_partial_numbers(self):
        examples = [
            ("Срок оплаты составляет 7 рабочих дней.", "в течение 7 рабочих дней", True),
            ("Общая сумма контракта составляет 167 366,40 руб.", "Цена контракта 167366,40 ₽", True),
            ("НДС — 5 процентов.", "НДС 5%", True),
            ("Дата 20.05.2026.", "20", False),
            ("Ставка 1/300.", "300", False),
            ("Цена 12 345,20 руб.", "345,20 руб.", False),
            ("НДС 20%.", "20 руб.", False),
            ("Срок 7 календарных дней.", "7 рабочих дней", False),
            ("Срок 17 рабочих дней.", "7 рабочих дней", False),
        ]
        for text, value, expected in examples:
            with self.subTest(value=value, text=text):
                self.assertEqual(_contains(text, value), expected)

    def test_missing_information_names_the_requested_fields(self):
        gap = chat.missing_information(["Дата оплаты?", "Номер поручения?"], "Когда заплатили и по какому поручению?")
        self.assertIn("не найдены дата оплаты и номер поручения", gap["text"])
        gap = chat.missing_information(["Номер УПД?", "Третья поставка?"], "Каков номер УПД по третьей поставке?")
        self.assertIn("не найден номер УПД по третьей поставке", gap["text"])

    def test_no_data_after_retry_is_scoped_and_never_credited_as_a_fact(self):
        class NoData(Model):
            def with_structured_output(self, schema, method, *, strict=None):
                if isinstance(schema, dict) and schema["title"] == "EvidenceCheck":
                    return RunnableLambda(lambda _: {key: {"source": "absent", "text": ""}
                                                     for key in schema["required"]})
                if schema is chat.GroundedAnswer:
                    def generate(messages):
                        again = json.loads(messages[-1].content)["missing"]
                        return {"parts": second if again else first}
                    return RunnableLambda(generate)
                return super().with_structured_output(schema, method, strict=strict)

        clauses = segment_text("2.1. " + QUOTE["quote"])
        hit = dict(clauses[0], clause_id="2.1")
        price = {"text": PRICE["text"], "fragments": [1]}
        missing = {"text": "Нет данных", "fragments": []}
        cases = [
            ([missing], [{"text": "Номер УПД не указан в предоставленных отрывках.", "fragments": []}]),
            ([price, missing], [missing]),
            ([missing], [price, {"text": TAX["text"], "fragments": [1]}]),
            ([missing], [{"text": "Цена равна 999 рублей.", "fragments": []}]),
        ]
        for index, (first, second) in enumerate(cases):
            diag = {}
            model = NoData([], facts=list(FACTS.values()))
            with self.subTest(index=index), patch.object(chat, "get_model", return_value=model), \
                    patch.object(chat, "retrieve", return_value=[hit]):
                answer = chat.ask("a"*32, chat.ChatRequest(question=QUESTION), clauses, diagnostics=diag)
                self.assertEqual(len(diag["assessments"]), 2)
                self.assertEqual(answer["complete"], index == 2)
                if index in (0, 1):
                    gap = answer["parts"][-1]
                    self.assertEqual(gap["kind"], "not_found")
                    self.assertEqual(gap["sources"], [])
                    self.assertIn("в просмотренных фрагментах", gap["text"].lower())
                    self.assertIn(FACTS["F2"] if index else QUESTION, gap["text"])
                    self.assertNotIn("УПД", gap["text"])
                    self.assertFalse(answer["notice"])
                    self.assertNotIn("F2", diag["assessments"][-1]["covered"])
                    if index:
                        self.assertEqual(answer["parts"][0]["text"], PRICE["text"])
                elif index == 2:
                    self.assertEqual(len(answer["parts"]), 2)
                    self.assertTrue(all(p["sources"] for p in answer["parts"]))
                else:
                    self.assertEqual(answer["parts"], [])

    def test_refusal_is_checked_against_verified_excerpts_before_publication(self):
        question = "Верно ли, что расторгнуть контракт можно только по решению суда?"
        clause = segment_text("12.3. Контракт может быть расторгнут по соглашению сторон или по решению суда.")[0]
        text = "Нет, возможно расторжение по соглашению сторон."
        class Refusal(Model):
            def with_structured_output(self, schema, method, *, strict=None):
                if schema is chat.GroundedAnswer:
                    return RunnableLambda(lambda _: {"parts": [{"text": "Нет данных", "fragments": []}]})
                if isinstance(schema, dict) and schema["title"] == "EvidenceCheck":
                    def check(messages):
                        data = json.loads(messages[-1].content)
                        self_test.assertEqual(data["excerpts"], {"E1": clause["text"]})
                        self_test.assertEqual(data["targets"], {"T1": question})
                        return {"T1": {"source": ref, "text": text}}
                    return RunnableLambda(check)
                if isinstance(schema, dict) and schema["title"] == "Coverage":
                    return RunnableLambda(lambda _: {"support": {"P1": {"S1": accepted}},
                                                     "facts": {"F1": "P1.1"}})
                return super().with_structured_output(schema, method, strict=strict)

        self_test = self
        for ref, accepted in (("E1", True), ("E1", False), ("E99", True)):
            diagnostics = {}
            with self.subTest(ref=ref, accepted=accepted), patch.object(chat, "get_model", return_value=Refusal([])), \
                    patch.object(chat, "retrieve", return_value=[dict(clause, clause_id="12.3")]):
                answer = chat.ask("a"*32, chat.ChatRequest(question=question), [clause], diagnostics=diagnostics)
                first, second = diagnostics["assessments"]
                self.assertNotIn("evidence_check", first)
                self.assertIn("evidence_check", second)
                if accepted and ref == "E1":
                    self.assertTrue(answer["complete"])
                    self.assertEqual(answer["parts"][0]["text"], text)
                    self.assertEqual(answer["parts"][0]["sources"][0]["quote"], clause["text"])
                else:
                    self.assertFalse(answer["parts"])
                    self.assertFalse(answer["complete"])

    def test_joint_audit_can_correct_old_claim_and_discard_duplicate(self):
        wrong = dict(PRICE, text="Цена 200 рублей.")
        first = review([wrong], {"P1": {"S1": True}}, {"F1": "P1.1"})
        second = review([PRICE, TAX, dict(TAX, text="Налог составляет 20 рублей.")],
                        {"A1": {"S1": False}, "P1": {"S1": True}, "P2": {"S1": True}, "P3": {"S1": False}},
                        {"F1": "P1.1", "F2": "P2.1"}, prior=first)
        self.assertEqual(second["answer"], {"parts": [PRICE, TAX], "complete": True})
        self.assertEqual(second["covered"]["F1"], "цена 120 рублей")

    def test_existing_answer_is_rechecked_instead_of_adding_a_refusal(self):
        first = review([PRICE, TAX], {"P1": {"S1": True}, "P2": {"S1": True}},
                       {"F1": "P1.1", "F2": ""})
        diag = {}
        model = Mock()
        model.with_structured_output.return_value.invoke.return_value = {"T1": {"source": "answered", "text": ""}}
        recovered = chat.check_gaps(model, QUESTION, [FACTS["F2"]], [dict(text=QUOTE["quote"])],
                                    first["answer"]["parts"], diag)
        self.assertFalse(recovered)
        self.assertFalse(diag["absent"])
        second = review(recovered, {"A1": {"S1": True}, "A2": {"S1": True}},
                        {"F1": "A1.1", "F2": "A2.1"}, prior=first, diagnostics=diag)
        self.assertEqual(second["answer"], {"parts": [PRICE, TAX], "complete": True})

    def test_day_type_conflict_uses_the_cited_unit(self):
        quote = dict(QUOTE, quote="Заказчик оплачивает товар в течение 7 рабочих дней.")
        parts = [{"text": f"Срок оплаты 7 {unit} дней.", "sources": [quote]}
                 for unit in ("календарных", "рабочих")]
        result = review(parts, {"P1": {"S1": True}, "P2": {"S1": True}}, {"F1": "P2.1"})
        self.assertEqual(result["answer"]["parts"], parts[1:])

    def test_schedule_does_not_keep_dates_missing_from_its_own_table(self):
        source = {"clause_id": "app2", "quote": "1 этап 01.02.2026 05.02.2026"}
        wrong = {"text": "Первый этап с 01.02.2026 и 01.04.2026, последний с 01.6.2026.", "sources": [source]}
        right = {"text": "Первый этап с 01.02.2026 по 05.02.2026.", "sources": [source]}
        diag = {}
        result = review([wrong, right], {"P1": {"S1": True}, "P2": {"S1": True}},
                        {"F1": "P2.1", "F2": "P1.1"}, diagnostics=diag)
        self.assertEqual(result["answer"]["parts"], [right])
        self.assertEqual(result["missing"], [FACTS["F2"]])
        self.assertEqual(diag["date_mismatches"], [wrong["text"]])

    def test_same_deadline_cannot_substitute_for_another_event(self):
        date = "16.02.2027"
        clause = dict(QUOTE, quote="Контракт действует по " + date)
        parts = [dict(text=t + date, sources=[clause]) for t in
                 ("Контракт действует до ", "Срок действия контракта установлен до ")]
        result = review(parts, {"P1": {"S1": True}, "P2": {"S1": True}},
                        {"F1": "P1.1", "F2": "P2.1"})
        self.assertEqual(result["answer"]["parts"], parts[:1])
        self.assertFalse(result["answer"]["complete"])

    def test_repeated_values_and_incompatible_dates_across_attempts(self):
        first = review([PRICE], {"P1": {"S1": True}}, {"F1": "P1.1"})
        yes = {"S1": True}
        second = review([dict(PRICE, text="Цена составляет 120 руб."), dict(PRICE, text="Цена 999 рублей."), TAX],
                        {"A1": yes, "P1": yes, "P2": yes, "P3": yes},
                        {"F1": "A1.1", "F2": "P3.1"}, prior=first)
        self.assertEqual(second["answer"]["parts"], [PRICE, TAX])
        parts = [{"text": f"Этап 1 начинается {date}.", "sources": [dict(QUOTE, quote=date)]}
                 for date in ["01.04.2026", "01.02.2026"]]
        diag = {}
        result = review(parts, {"P1": yes, "P2": yes}, {"F1": "P1.1"}, diagnostics=diag)
        self.assertTrue(diag["conflicts"])
        self.assertFalse(result["answer"]["parts"])
        self.assertFalse(result["covered"])
        parts[1]["text"] = "Этап 2 начинается 01.02.2026."
        result = review(parts, {"P1": yes, "P2": yes}, {"F1": "P1.1", "F2": "P2.1"})
        self.assertEqual(result["answer"]["parts"], parts)

    def test_one_search_two_facts_and_one_shared_clause(self):
        class PriceModel(Model):
            def with_structured_output(self, schema, method, *, strict=None):
                if schema is chat.SearchPlan:
                    return super().with_structured_output(schema, method, strict=strict)
                if schema is chat.GroundedAnswer:
                    def respond(messages):
                        data = json.loads(messages[-1].content)
                        self_test.assertEqual(data["facts"], list(FACTS.values()))
                        self_test.assertEqual(data["subquestions"], [QUESTION])
                        return {"parts": [{"text": p["text"], "fragments": [1]} for p in (PRICE, TAX)]}
                    return RunnableLambda(respond)
                self_test.assertIs(strict, True)
                fields = schema["properties"]
                self_test.assertEqual(fields["facts"]["required"], ["F1", "F2"])
                self_test.assertEqual(fields["support"]["required"], ["P1", "P2"])
                self_test.assertEqual(fields["support"]["properties"]["P2"]["required"], ["S1"])
                self_test.assertFalse(fields["facts"]["additionalProperties"])
                return RunnableLambda(lambda msgs: {
                    "support": supported(json.loads(msgs[-1].content)["parts"]),
                    "facts": {"F1": "P1.1", "F2": "P2.1"}})

        self_test = self
        model = PriceModel([], facts=list(FACTS.values()))
        clauses = segment_text("2.1. " + QUOTE["quote"])
        diag = {}
        with patch.object(chat, "get_model", return_value=model), patch.object(
            chat, "retrieve", return_value=[dict(clauses[0], clause_id="2.1")]
        ) as search:
            answer = chat.ask("a"*32, chat.ChatRequest(question=QUESTION), clauses, diagnostics=diag)
        self.assertEqual(search.call_count, 1)
        self.assertEqual(model.turns, 0)
        self.assertTrue(answer["complete"])
        self.assertEqual([p["text"] for p in answer["parts"]], [PRICE["text"], TAX["text"]])
        self.assertEqual(diag["facts"], FACTS)

    def test_proof_from_quote_alone_cannot_cover_a_missing_fact(self):
        for evidence in ("НДС 20 рублей", "20", "", None, 33473):
            with self.subTest(evidence=evidence):
                diag = {}
                result = review([PRICE], {"P1": {"S1": True}},
                                {"F1": "P1.1", "F2": evidence}, diagnostics=diag)
                self.assertIn("F2", diag["unresolved"])
                self.assertFalse(result["answer"]["complete"])
                self.assertEqual(result["missing"], [FACTS["F2"]])
                self.assertEqual(result["answer"]["parts"], [PRICE])

    def test_unknown_fact_number_does_not_remove_supported_parts(self):
        result = review([PRICE, TAX], {"P1": {"S1": True}, "P2": {"S1": True}},
                        {"F1": "P1.1", "33473": "P2.1"})
        self.assertEqual(result["answer"]["parts"], [PRICE, TAX])
        self.assertEqual(result["missing"], [FACTS["F2"]])

    def test_support_is_local_and_checked_fail_closed(self):
        for flags in ({}, {"S0": True}, {"S1": False}, {"S1": "true"}, {"S1": True, "S2": True}, None):
            with self.subTest(flags=flags):
                result = review([PRICE, TAX], {"P1": {"S1": True}, "P2": flags},
                                {"F1": "P1.1", "F2": "P2.1"})
                self.assertFalse(result["answer"]["complete"])
                self.assertEqual(result["answer"]["parts"], [PRICE])
                self.assertEqual(result["missing"], [FACTS["F2"]])

    def test_retry_adds_another_fact_from_the_same_source(self):
        first = review([PRICE], {"P1": {"S1": True}}, {"F1": "P1.1", "F2": ""})
        second = review([TAX], {"P1": {"S1": True}}, {"F2": "P1.1"}, prior=first)
        self.assertEqual(second["answer"], {"parts": [PRICE, TAX], "complete": True})
        self.assertEqual(second["missing"], [])

    def test_invalid_facts_do_not_become_search_requests(self):
        plan = chat.SearchPlan(complexity="simple", follow_up="", queries=[],
                               facts=["", "33473", "Когда платят по п. 7.1?"])
        req = chat.ChatRequest(question=QUESTION)
        self.assertEqual(chat.plan_route(req, plan)["facts"], {"F1": QUESTION})
        plan.facts = ["Цена?", "цена", " Сумма  НДС? "]
        self.assertEqual(chat.plan_route(req, plan)["facts"], {"F1": "Цена?", "F2": "Сумма НДС?"})
