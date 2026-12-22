import json
import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from backend import main
from backend.common.segment import segment_text
from backend.risk import risk_agent as agent
from backend.risk.risk_conditions import finding_mismatch, payment_roles, renewal_basis, reversed_payment


TEXT = "1. Предмет договора\n1.1. Поставщик передаёт товар заказчику.\nПриложение № 1\nУсловия поставки."
CARD = {"groups": {"subject": {"facts": [{"attributes": {"kind": "Поставка товара"}}]}}}
COMPARISON = dict(customer_terms="Заказчик принимает товар.", counterparty_terms="Поставщик передаёт товар.",
                  exceptions="Особые условия не найдены.", impact="Дополнительной нагрузки нет.")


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
        return agent.Verdict(**COMPARISON, finding="в изученных условиях признаки не выявлены", explanation="Тестовый вывод.",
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
                    self.assertEqual(check["comparison"], COMPARISON)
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
                return agent.Verdict(**COMPARISON, finding="не хватает существенных сведений", explanation="Нужно уточнить условие.",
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

    def test_refusal_includes_party_headings_and_conditions_without_keyword(self):
        text = ("7. Условия расторжения\n"
                "7.1. Покупатель вправе:\n"
                "7.1.1. Расторгнуть договор в одностороннем порядке.\n"
                "7.2. Основания одностороннего отказа по инициативе исполнителя:\n"
                "7.2.1. При повторном нарушении срока оплаты.\n"
                "7.2.2. В любое время без указания причин.")
        clauses = {c["id"]: c for c in segment_text(text)}
        ctx = agent.RiskContext(clauses, "Односторонний отказ", "223-ФЗ", ())
        with patch.object(agent, "clause_hits", return_value=[]):
            ids = [p["clause_id"] for p in agent.initial_pages(ctx)]
        self.assertEqual(ids, ["7.1", "7.1.1", "7.2", "7.2.1", "7.2.2"])

    def test_special_penalties_survive_many_standard_clauses_and_keep_offsets(self):
        text = "5. Ответственность сторон\n" + "".join(
            f"5.{i}. Пеня начисляется за каждый день просрочки исполнения Заказчиком обязательств.\n"
            for i in range(1, 26))
        text += ("5.26. Покупатель не несет ответственности при задержке предоставления документов.\n"
                 "5.27. Заказчик оплачивает услуги за вычетом суммы неустойки.\n"
                 "5.28. Штраф уплачивается подрядчиком в трехдневный срок по требованию.\n"
                 "Приложение № 3\n" + "Условия выдачи товара. " * 120 +
                 "За отказ от уведомления поставщик уплачивает штраф в размере 37 000 рублей.")
        clauses = {c["id"]: c for c in segment_text(text)}
        ctx = agent.RiskContext(clauses, "Несимметричная неустойка", "44-ФЗ", ())
        pages = agent.initial_pages(ctx)
        self.assertLessEqual(len(pages), agent.MAX_WINDOWS)
        self.assertLessEqual(sum(len(p["text"]) for p in pages), agent.MAX_INITIAL_CHARS)
        self.assertTrue({"5.26", "5.27", "5.28"} <= {p["clause_id"] for p in pages})
        catalog = agent.evidence_catalog(pages, [], clauses)
        self.assertTrue(any("37 000 рублей" in ref["quote"] for ref in catalog.values()))
        for ref in catalog.values():
            self.assertEqual(text[ref["start"]:ref["end"]], ref["quote"])

    def test_comparison_precedes_finding_in_one_structured_answer(self):
        schemas, prompts = [], []

        class CompareModel(ScriptedModel):
            def step(self, messages):
                return AIMessage(content="Достаточно источников.")

            def with_structured_output(self, schema, method):
                schemas.append(schema)
                return super().with_structured_output(schema, method)

            def report(self, messages):
                prompts.append(messages)
                refs = re.findall(r"^\[([^\]]+)\]", messages[-1].content, re.M)
                penalty = messages[-1].content.startswith("Несимметричная неустойка")
                return dict(customer_terms="Пеня 0,1%.", counterparty_terms="Пеня 0,1%.",
                            exceptions="Удержание из оплаты.", impact="Поставщик получит меньше.",
                            finding="выявлено неблагоприятное условие" if penalty else "в изученных условиях признаки не выявлены",
                            explanation="Условие проверено.", clause_refs=[refs[0]], norm_refs=[refs[-1]])

        text = ("4. Ответственность сторон\n4.1. Пеня каждой стороны 0,1%. "
                "Заказчик вправе удержать сумму штрафа из оплаты.")
        with patch.object(agent, "get_model", return_value=CompareModel()):
            checks = agent.check_risks(segment_text(text), "44-ФЗ")
        self.assertEqual(len(prompts), 3)
        for risk, schema in zip(agent.RISK_TASKS, schemas, strict=True):
            fields = list(schema["properties"])
            self.assertEqual(schema["required"], fields)
            norm_refs = schema["properties"]["norm_refs"]
            if risk == "Автопролонгация":
                self.assertEqual(fields[-4:], ["norm_refs", "clause_refs", "finding", "explanation"])
                self.assertIn(agent.NO_NORM, norm_refs["items"]["enum"])
            else:
                self.assertEqual(fields[-4:], ["finding", "explanation", "clause_refs", "norm_refs"])
                self.assertNotIn(agent.NO_NORM, norm_refs["items"]["enum"])
            for name in ("customer_terms", "counterparty_terms", "exceptions", "impact"):
                self.assertIn(name, schema["required"])
                self.assertLess(fields.index(name), fields.index("finding"))
        self.assertIn("практический риск", prompts[-1][0].content)
        self.assertIn("при равных ставках", prompts[-1][1].content)
        self.assertEqual(checks[-1]["status"], "risk_found")
        self.assertEqual(checks[-1]["comparison"]["impact"], "Поставщик получит меньше.")
        self.assertTrue(checks[-1]["sources"] and checks[-1]["norms"])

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
                verdict = agent.Verdict(**COMPARISON, finding=finding, explanation="Вывод", clause_refs=["п.12.1@0"], norm_refs=["norm@0"])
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
                return agent.Verdict(**COMPARISON, finding="выявлено неблагоприятное условие", explanation="Пример.", clause_refs=[],
                                     norm_refs=["gk2/523/1@0"])

        model = LoopModel()
        with patch.object(agent, "get_model", return_value=model):
            checks = agent.check_risks(segment_text(TEXT), "44-ФЗ")
        self.assertEqual(model.reads, [None] * (agent.MAX_ROUNDS - 1))
        self.assertEqual(model.steps, 3 * agent.MAX_ROUNDS)
        self.assertEqual([c["status"] for c in checks], ["insufficient"] * 3)


class FinalReviewTest(unittest.TestCase):
    def review(self, risk, quote, *answers):
        context = agent.RiskContext({}, risk, "44-ФЗ", ())
        catalog = {
            "п.1@0": dict(clause_id="1", quote=quote),
            "law@0": dict(norm_id="law", quote="Пример нормы.", edition_date="2026-01-01"),
        }
        model = Mock()
        reporter = model.with_structured_output.return_value
        reporter.invoke.side_effect = [
            dict(COMPARISON, finding="выявлено неблагоприятное условие", explanation="Пример.",
                 clause_refs=["п.1@0"], norm_refs=["law@0"]) | answer
            for answer in answers]
        result = agent.assess(model, context, catalog)
        self.assertEqual(reporter.invoke.call_count, len(answers))
        return result, reporter.invoke.call_args.args[0], model.with_structured_output.call_args.args[0]

    def test_explicit_and_silent_renewal_versus_other_deadlines(self):
        examples = [
            "Договор автоматически продлевается на год.",
            "Если ни одна из сторон не заявит об отказе, договор действует еще один год.",
            "При отсутствии возражений сторон срок действия договора продлевается на двенадцать месяцев.",
            "Контракт считается заключённым на новый срок, если сторона не направит уведомление.",
        ]
        for quote in examples:
            with self.subTest(quote=quote):
                result, _, _ = self.review("Автопролонгация", quote, {})
                self.assertEqual(result["status"], "risk_found")
        for quote in [
            "Пеня начисляется за каждый день просрочки после истечения срока исполнения обязательства.",
            "Гарантийный срок автоматически продлевается на период ремонта.",
            "Срок исполнения обязательств по договору автоматически продлевается на время наводнения.",
            "Договор на новый срок продлевается только по письменному соглашению сторон.",
            "Договор может быть продлен на следующий год.",
            "Договор продлевается на очередной год по взаимному письменному согласию сторон.",
            "Договор не подлежит автоматической пролонгации.",
            "Автоматическая пролонгация не предусмотрена.",
            "Истечение срока договора не освобождает стороны от ответственности.",
        ]:
            with self.subTest(quote=quote):
                self.assertFalse(renewal_basis(quote))

    def test_renewal_skips_penalties_but_keeps_mixed_clauses(self):
        text = ("5. Срок договора\n"
                "5.1. Договор вступает в силу с даты заключения.\n"
                "5.2. Пеня начисляется со дня истечения срока исполнения обязательства.\n"
                "5.3. Договор автоматически продлевается на год. Условие о пенях сохраняется.")
        clauses = {c["id"]: c for c in segment_text(text)}
        ctx = agent.RiskContext(clauses, "Автопролонгация", "44-ФЗ", ())
        ids = {p["clause_id"] for p in agent.initial_pages(ctx)}
        self.assertEqual(ids, {"5.1", "5.3"})

    def test_renewal_retries_once_without_forcing_a_negative(self):
        quote = "На время ремонта гарантийный срок продлевается."
        result, messages, _ = self.review("Автопролонгация", quote, {},
                                          dict(finding="в изученных условиях признаки не выявлены"))
        self.assertEqual(result["status"], "not_found")
        self.assertIn("автопролонгацию", messages[0].content)
        self.assertIn(result["retry_reason"], messages[-1].content)
        repeated, _, _ = self.review("Автопролонгация", quote, {}, {})
        self.assertEqual((repeated["status"], repeated["issue_kind"]), ("insufficient", "references"))

    def test_missing_norm_requires_explicit_selection_or_abstention(self):
        risk = "Несимметричная неустойка"
        result, _, schema = self.review(risk, "Поставщик уплачивает Заказчику штраф.", dict(norm_refs=[]), {})
        field = schema["properties"]["norm_refs"]
        self.assertEqual(field["minItems"], 1)
        self.assertEqual(set(field["items"]["enum"]), {"law@0", agent.NO_NORM})
        self.assertEqual(result["status"], "risk_found")
        self.assertEqual([n["norm_id"] for n in result["norms"]], ["law"])
        repeated, _, _ = self.review(risk, "Штраф.", dict(norm_refs=[]), dict(norm_refs=[]))
        self.assertEqual(repeated["issue_kind"], "references")
        self.assertEqual(repeated["norms"], [])
        gap, _, _ = self.review(risk, "Штраф.", dict(finding="не хватает существенных сведений",
                                                    norm_refs=[agent.NO_NORM]))
        self.assertEqual(gap["issue_kind"], "missing")
        self.assertEqual(gap["norms"], [])

    def test_positive_impact_with_wrong_finding_is_rechecked(self):
        quote = "Заказчик вправе в любое время отказаться от договора."
        for finding in ("не хватает существенных сведений", "источники противоречат друг другу",
                        "в изученных условиях признаки не выявлены"):
            with self.subTest(finding=finding):
                result, messages, _ = self.review(
                    "Односторонний отказ", quote,
                    dict(finding=finding, impact="Выявлено неблагоприятное условие для Поставщика."),
                    dict(impact="Поставщик может потерять заказ.", explanation="Заказчик может выйти без причины."))
                self.assertIn("последств", result["retry_reason"])
                self.assertIn(result["retry_reason"], messages[-1].content)
                self.assertIn(quote, messages[-1].content)
                self.assertEqual(result["status"], "risk_found")
                self.assertEqual(result["sources"][0]["quote"], quote)

    def test_explanation_mismatch_does_not_force_a_positive(self):
        clear = dict(finding="в изученных условиях признаки не выявлены", explanation="Риск не выявлен.")
        result, _, _ = self.review(
            "Несимметричная неустойка", "У обеих сторон одинаковые пени.",
            dict(finding="не хватает существенных сведений", explanation="Выявлено неблагоприятное условие."), clear)
        self.assertIn("пояснении", result["retry_reason"])
        self.assertEqual(result["status"], "not_found")

    def test_repeated_mismatch_is_separate_from_missing_data_and_bad_citations(self):
        wrong = dict(explanation="В изученных условиях признаки не выявлены.")
        repeated, _, _ = self.review("Односторонний отказ", "Заказчик вправе отказаться.", wrong, wrong)
        self.assertEqual((repeated["status"], repeated["issue_kind"]), ("insufficient", "inconsistent"))
        self.assertNotIn("comparison", repeated)
        self.assertTrue(repeated["sources"] and repeated["norms"])
        bad, _, _ = self.review("Односторонний отказ", "Условие.", wrong, dict(clause_refs=["п.нет@0"]))
        self.assertEqual((bad["status"], bad["issue_kind"]), ("insufficient", "references"))

    def test_consistency_check_respects_negation_and_real_gaps(self):
        self.assertIsNone(finding_mismatch("not_found", "Не выявлено неблагоприятное условие.",
                                           "Условие не создаёт риск для поставщика."))
        self.assertIsNone(finding_mismatch("not_found", "Риск не был выявлен.",
                                           "В договоре не было выявлено неблагоприятное условие."))
        self.assertIsNone(finding_mismatch("insufficient", "Отсутствует приложение.",
                                           "Недостаточно данных для оценки риска."))
        self.assertTrue(finding_mismatch("not_found", "Удержание создаёт риск для подрядчика.", "Условие есть."))
        self.assertTrue(finding_mismatch("risk_found", "Нет приложения.", "Не хватает существенных сведений."))

    def test_payment_direction_uses_both_roles(self):
        for text, payer, recipient in [
            ("Поставщик вправе взыскать с Заказчика штраф.", "Заказчик", "Поставщик"),
            ("Поставщик выплачивает Заказчику штраф.", "Поставщик", "Заказчик"),
            ("Неустойка уплачивается подрядчиком заказчику в пятидневный срок.", "Подрядчик", "Заказчик"),
            ("Покупатель вправе направить Исполнителю требование об уплате пени.", "Исполнитель", "Покупатель"),
        ]:
            with self.subTest(text=text):
                self.assertEqual(list(payment_roles(text)), [(payer, recipient, None)])
        self.assertFalse(list(payment_roles("Штраф предусмотрен для сторон договора.")))

    def test_reversed_fixed_fine_and_ambiguous_amount(self):
        quote = "Заказчик вправе предъявить Поставщику требование об уплате штрафа в размере 100 000 (ста тысяч) рублей."
        wrong = "Заказчик обязан оплатить штраф в размере 100 000 рублей."
        right = "Поставщик платит штраф в размере 100000 рублей по требованию заказчика."
        result, messages, _ = self.review("Несимметричная неустойка", quote,
                                          dict(explanation=wrong), dict(explanation=right))
        self.assertEqual(result["explanation"], right)
        self.assertIn("плательщик Поставщик, получатель Заказчик", messages[-1].content)
        self.assertIn("Перепутаны стороны", result["retry_reason"])
        repeated, _, _ = self.review("Несимметричная неустойка", quote,
                                     dict(explanation=wrong), dict(explanation=wrong))
        self.assertEqual((repeated["status"], repeated["issue_kind"]), ("insufficient", "references"))
        self.assertNotIn("comparison", repeated)
        sources = [dict(quote=quote), dict(quote="Заказчик уплачивает Поставщику штраф в размере 100 000 рублей.")]
        self.assertIsNone(reversed_payment(sources, [wrong]))
        self.assertIsNone(reversed_payment(sources[:1], [wrong.replace("100 000", "200 000")]))
