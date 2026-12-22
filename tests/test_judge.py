"""Проверка судьи без работающей модели и исходников договоров."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx

from eval import common
from eval.fields import judge
from eval.fields.judge import Decision, evaluate, guard, validate


def decision(pid="p1", verdict="correct", wrong=()):
    return Decision(prediction_id=pid, verdict=verdict,
                    wrong_attributes=list(wrong), reason="Проверено")


class JudgeTests(unittest.TestCase):
    def setUp(self):
        self.attrs = dict(term="По рабочим дням с 08:00 до 14:00 по Москве",
                          party="Поставщик", day_type=None)
        self.gold = dict(id="d", fields=[dict(id="hours", group="deadlines", status="stated",
                                              attributes=self.attrs, evidence_sets=[["a"]])],
                         evidence={"a": dict(clause_id="3.1", quote="с 08:00 до 14:00")})
        self.pred = dict(attributes=dict(term="В рабочие дни с 8.00 до 14.00 по Москве",
                                         party="Поставщик", day_type="рабочие"), sources=[])
        self.group = dict(status="found", counts=dict(expected=2, matched_values=1),
                          items=[dict(id="hours", outcome="missing", expected=self.attrs,
                                      evidence_sets=[["a"]], prediction=None,
                                      attribute_matches=dict.fromkeys(self.attrs, False)),
                                 dict(id="exact", outcome="exact", bucket="facts", expected=self.attrs,
                                      evidence_sets=[["a"]], attribute_matches=dict.fromkeys(self.attrs, True))],
                          unpaired=[dict(bucket="review_facts", prediction=self.pred)])
        self.gold["fields"].append(dict(self.gold["fields"][0], id="exact"))

    def check_batch(self, d):
        return evaluate("deadlines", self.group, self.gold, lambda _: d)

    def test_strict_locked_unpaired_recovered(self):
        def answer(data):
            self.assertEqual(data["reference"]["attributes"], self.attrs)
            self.assertEqual(data["evidence"]["a"]["clause_id"], "3.1")
            return decision()
        g = evaluate("deadlines", self.group, self.gold, answer)
        self.assertEqual(g["items"]["hours"]["verdict"], "correct")
        c = judge.summary([{"groups": {"deadlines": g}}])["total"]
        self.assertEqual((c["strict_recall"], c["semantic_recall"], c["correct_with_star"]), (.5, 1, 1))

    def test_precision_includes_strict_and_unpaired_predictions(self):
        self.group["unpaired"].append(dict(bucket="facts", prediction=self.pred))
        for complete in (False, True):
            self.gold["complete_groups"] = ["deadlines"] if complete else []
            g = self.check_batch(decision())
            c = judge.summary([{"groups": {"deadlines": g}}])["total"]
            self.assertEqual((c["correct"], c["unpaired"], c["predicted"]), (2, 1, 3))
            self.assertEqual(c["precision_vs_reference"], 2 / 3)
            self.assertEqual(c["precision"], 2 / 3 if complete else None)
            g["items"]["hours"]["verdict"] = "pending"
            c = judge.summary([{"groups": {"deadlines": g}}])["total"]
            self.assertIsNone(c["precision_vs_reference"])
            self.assertIsNone(c["precision"])

    def test_missing_and_exact_without_api(self):
        self.group["unpaired"] = []
        g = evaluate("deadlines", self.group, self.gold, lambda _: self.fail())
        self.assertEqual(g["items"]["hours"]["verdict"], "missing")
        self.assertEqual(g["items"]["exact"]["source"], "strict")

    def test_reject_inconsistent_decision(self):
        data = {"predictions": {"p1": {}}, "reference": {"keys": ["term"]}}
        for d in (decision("p2"), decision("-", "correct"), decision(verdict="missing"),
                  decision(verdict="partial"), decision(wrong=["term"]),
                  decision(verdict="incorrect", wrong=["fake"])):
            with self.subTest(d=d), self.assertRaises(ValueError):
                validate(d, data)
        validate(decision("-", "missing"), data)

    def test_no_credit_for_partial_or_wrong(self):
        for status in ("partial", "incorrect"):
            g = self.check_batch(decision(verdict=status, wrong=["term"]))
            c = judge.summary([{"groups": {"deadlines": g}}])["total"]
            self.assertEqual(c["semantic_recall"], .5)
            self.assertEqual(c[status], 1)

    def test_guard_does_not_accept_wrong_party_or_time(self):
        self.pred["attributes"].update(party="Заказчик", term="с 8.00 до 15.00 по Москве")
        result = self.check_batch(decision())["items"]["hours"]
        self.assertEqual(result["verdict"], "review")
        self.assertEqual(set(result["blocked"]), {"party", "term"})

    def test_guard_numbers(self):
        for field, a, b in [
            ("term", "7 рабочих дней", "7 календарных дней"),
            ("term", "7 рабочих дней", "17 рабочих дней"),
            ("term", "По 16.02.2027", "По 17.02.2027"),
            ("amount_or_rate", "1/300 ставки", "1/100 ставки"),
            ("amount", "100.01 RUB", "100,02 руб."),
            ("vat", "5%", "включено"),
            ("day_type", "рабочие", "банковские"),
        ]:
            with self.subTest(field=field):
                self.assertIn(field, guard(dict(status="stated", attributes={field: a}), {field: b}, {}))

    def test_response_schema_and_retry(self):
        attempts = []
        def handler(req):
            self.assertEqual(req.url.path, "/v1/chat/completions")
            data = json.loads(req.content)
            self.assertEqual(data["response_format"]["type"], "json_schema")
            attempts.append(data)
            schema = data["response_format"]["json_schema"]["schema"]["properties"]
            self.assertEqual(schema["prediction_id"]["enum"], ["p1", "-"])
            self.assertIn("term", schema["wrong_attributes"]["items"]["enum"])
            raw = decision().model_dump_json() if len(attempts) == 2 else "not JSON"
            return httpx.Response(200, json={"choices": [{"message": {"content": raw}}]})
        with httpx.Client(base_url="http://test/v1", transport=httpx.MockTransport(handler)) as client:
            g = evaluate("deadlines", self.group, self.gold, lambda data: judge.request(client, "test", data))
        self.assertEqual(len(attempts), 2)
        self.assertIn("json_invalid", g["diagnostics"]["hours"][0]["error"])
        self.assertIn("retry_hint", attempts[1]["messages"][1]["content"])
        self.assertEqual(g["items"]["hours"]["verdict"], "correct")

    def test_failed_call_not_scored_as_missing(self):
        def unavailable(_):
            raise httpx.ConnectError("unavailable")
        with tempfile.TemporaryDirectory() as temp, patch.object(judge, "RESULTS", Path(temp)):
            gold = Path(temp) / "gold.json"
            gold.write_text(json.dumps(dict(version=1, documents=[self.gold])))
            path = Path(temp) / "fields_test.json"
            report = dict(version=1, documents=[dict(id="d", filename="test", groups={"deadlines": self.group})],
                          summary=dict(total=dict(expected=2, matched_values=1)))
            path.write_text(json.dumps(report))
            with patch.object(judge, "GOLD", gold), patch("builtins.print"):
                self.assertEqual(judge.run(path, unavailable, "test"), 1)
            total = json.loads(next(Path(temp).glob("judge_*.json")).read_text())["summary"]["total"]
            self.assertIsNone(total["semantic_recall"])
            self.assertEqual(total["pending"], 1)
            self.assertEqual(total["strict_recall"], .5)
            self.assertEqual(json.loads(path.read_text()), report)

    def test_separate_judge_does_not_inherit_other_key(self):
        values = dict(LLM_BASE_URL="http://old/v1", LLM_MODEL="extractor", LLM_API_KEY="private",
                      JUDGE_BASE_URL="http://new/v1", JUDGE_MODEL="judge")
        with patch.object(common, "dotenv_values", return_value=values), patch.dict("os.environ", clear=True):
            self.assertEqual(judge.model_settings(), ("http://new/v1", "judge", None))

    def add_second(self):
        attrs = dict(self.attrs, term="10 рабочих дней", day_type="рабочие")
        self.gold["fields"].append(dict(self.gold["fields"][0], id="second", attributes=attrs))
        self.group["items"].append(dict(self.group["items"][0], id="second", expected=attrs))
        self.group["unpaired"].append(dict(bucket="facts", prediction=dict(attributes=attrs, sources=[])))
        self.group["counts"]["expected"] += 1

    def test_competing_references_cannot_both_claim_one_prediction(self):
        self.add_second()
        calls = []
        def answer(data):
            calls.append(list(data["predictions"]))
            return decision("p1" if "p1" in data["predictions"] else "p2")
        g = evaluate("deadlines", self.group, self.gold, answer)
        self.assertEqual(calls[-1], ["p2"])
        self.assertEqual(g["items"]["hours"]["prediction_id"], "p1")
        self.assertEqual(g["items"]["second"]["prediction_id"], "p2")
        self.assertFalse(g["unpaired"])

    def test_error_is_local_and_resume_skips_successes(self):
        self.add_second()
        def answer(data):
            if data["reference"]["attributes"]["term"] == "10 рабочих дней":
                return decision("p2", "partial")
            return decision()
        with tempfile.TemporaryDirectory() as temp, patch.object(judge, "RESULTS", Path(temp)):
            path = Path(temp) / "fields_test.json"
            path.write_text(json.dumps(dict(version=1, documents=[dict(id="d", filename="test",
                groups={"deadlines": self.group})], summary=dict(total=dict(expected=3, matched_values=1)))))
            gold = Path(temp) / "gold.json"
            gold.write_text(json.dumps(dict(version=1, documents=[self.gold])))
            with patch.object(judge, "GOLD", gold), patch("builtins.print"):
                self.assertEqual(judge.run(path, answer, "test"), 1)
                f = next(Path(temp).glob("judge_*.json"))
                previous = json.loads(f.read_text())
                total = previous["summary"]["total"]
                self.assertEqual((total["pending"], total["correct"], total["missing"]), (1, 2, 0))
                self.assertIsNone(total["semantic_recall"])
                self.assertEqual(previous["calls"], 3)
                with self.assertRaises(ValueError):
                    judge.run(path, answer, "different", previous=previous)
                def retry(data):
                    self.assertEqual(data["reference"]["attributes"]["term"], "10 рабочих дней")
                    return decision("p2")
                self.assertEqual(judge.run(path, retry, "test", previous=previous), 0)
                final = json.loads(next(p for p in Path(temp).glob("judge_*.json") if p != f).read_text())
                self.assertEqual(final["calls"], 1)
                self.assertEqual(final["reused"], 1)
                self.assertEqual(final["summary"]["total"]["semantic_recall"], 1)
                self.assertEqual(previous, json.loads(f.read_text()))

    def test_small_portions_keep_all_candidates_and_evidence_local(self):
        self.gold["evidence"]["unused"] = dict(clause_id="0", quote="private")
        self.group["unpaired"] *= 9
        seen = set()
        def answer(data):
            self.assertNotIn("unused", data["evidence"])
            self.assertLessEqual(len(data["predictions"]), 3)
            seen.update(data["predictions"])
            if "p9" in data["predictions"]:
                return decision("p9")
            return decision("-", "missing")
        g = evaluate("deadlines", self.group, self.gold, answer, size=3)
        self.assertEqual(len(seen), 9)
        self.assertEqual(g["items"]["hours"]["prediction_id"], "p9")
        self.assertEqual(len(g["unpaired"]), 8)

    def test_wrong_trigger_even_when_term_repeats_correct_event(self):
        row = dict(status="stated", attributes=dict(trigger="Подача заявки заказчика"))
        answer = dict(trigger="Дата заключения контракта", term="5 рабочих дней после подачи заявки")
        self.assertIn("trigger", guard(row, answer, {}))

    def test_sending_and_receiving_are_different_triggers(self):
        row = dict(status="stated", attributes=dict(trigger="Направление акта по электронной почте"))
        self.assertFalse(guard(row, dict(trigger="Отправка акта исполнителю по электронной почте"), {}))
        self.assertIn("trigger", guard(row, dict(trigger="Получение акта по электронной почте"), {}))

    def test_duration_in_words_must_agree_with_number_and_unit(self):
        row = dict(status="stated", attributes=dict(term="Не более 16 рабочих часов"))
        for term in ("не более 16 (шестнадцати) рабочих часов", "не более шестнадцати рабочих часов"):
            self.assertFalse(guard(row, dict(term=term), {}))
        for term in ("16 (семнадцати) рабочих часов", "16 (шестнадцати) рабочих дней",
                     "16 (шестнадцати) календарных часов", "16"):
            self.assertIn("term", guard(row, dict(term=term), {}))

    def test_claim_needs_consequence_of_silence_only_if_stated(self):
        base = dict(kind="До обращения в суд", rule="Претензия через ЕИС")
        row = dict(status="stated", attributes=dict(base, rule=base["rule"] + ". Молчание означает признание требований."))
        for suffix in ("", "Молчание не означает признание требований.", "Если нет ответа, можно обратиться в суд."):
            self.assertIn("rule", guard(row, dict(base, rule=base["rule"] + ". " + suffix), {}))
        for suffix in ("При отсутствии ответа требования считаются признанными.",
                       "Если ответ не дан, сторона признаёт требования."):
            self.assertFalse(guard(row, dict(base, rule=base["rule"] + ". " + suffix), {}))
        self.assertFalse(guard(dict(status="stated", attributes=base), dict(base, rule="Претензия по ЕИС"), {}))

    def test_correct_after_retry_does_not_log_provider_content(self):
        def answer(data):
            if "retry_hint" not in data:
                return Decision.model_validate_json('{"reason":"sensitive text"}')
            return decision()
        g = evaluate("deadlines", self.group, self.gold, answer)
        self.assertNotIn("sensitive text", str(g["diagnostics"]))
        self.assertEqual(g["items"]["hours"]["verdict"], "correct")

    def test_clause_numbers_are_not_durations(self):
        for a, b in [
            ("7 рабочих дней", "7 рабочих дней с даты подписания документа по пункту 4.4. контракта"),
            ("1 месяц", "в течение одного месяца с даты поставки"),
            ("20 рабочих дней", "двадцати рабочих дней согласно п. 6.4"),
        ]:
            with self.subTest(b=b):
                self.assertEqual(guard(dict(status="stated", attributes=dict(term=a)), dict(term=b), {}), {})
        for b in ["7 (пяти) рабочих дней", "7 рабочих часов", "7 дней до 01.02.2027",
                  "7 рабочих дней, пункт 1.5%", "17 рабочих дней по пункту 4.4."]:
            row = dict(status="stated", attributes=dict(term="7 рабочих дней"))
            self.assertIn("term", guard(row, dict(term=b), {}))

    def test_required_fields_and_initiator(self):
        for field, a, b in [
            ("initiator", "Любая сторона", "Суд"),
            ("procedure", "Предварительная претензия обязательна", None),
            ("limits", "Не более 10%", ""),
            ("term", "7 рабочих дней", "null"),
            ("amount", "500 руб.", None),
        ]:
            row = dict(status="stated", attributes={field: a})
            self.assertIn(field, guard(row, {field: b, "comment": "500 руб."}, {}))
        row = dict(status="stated", attributes={"trigger": "с даты поставки"})
        self.assertFalse(guard(row, {"trigger": None, "term": "7 дней с даты поставки"}, {}))

    def test_notice_period_clause_reference_cannot_hide_a_changed_term(self):
        row = dict(status="stated", attributes={"notice_period": "В течение 3 рабочих дней после решения"})
        correct = "В течение трех рабочих дней с даты принятия решения (согласно 8.6)."
        self.assertFalse(guard(row, {"notice_period": correct}, {}))
        for value in (correct.replace("трех", "четырех"), correct.replace("рабочих", "календарных"),
                      correct.replace("8.6", "18.06.2026"), correct.replace("8.6", "8.6%")):
            self.assertIn("notice_period", guard(row, {"notice_period": value}, {}))

    def test_general_right_cannot_be_granted_only_to_one_party(self):
        row = dict(status="stated", attributes={"initiator": "Любая сторона"})
        for role in ("Суд", "Заказчик", "Поставщик", "Обе стороны"):
            self.assertIn("initiator", guard(row, {"initiator": role}, {}))
        for role in ("Каждая из сторон", "Любая из сторон", "Поставщик или Заказчик"):
            aliases = {"заказчик": [], "поставщик": []}
            self.assertFalse(guard(row, {"initiator": role}, aliases))
        mandatory = dict(status="stated", attributes={"method": "Обязательный односторонний отказ"})
        self.assertIn("method", guard(mandatory, {"method": "Односторонний отказ"}, {}))

    def test_month_name_and_separate_survival_condition(self):
        row = dict(status="stated", attributes={"term": "До 31.12.2027"})
        good = "до 31 декабря 2027 года"
        self.assertFalse(guard(row, {"term": good}, {}))
        for other in ("до 30 декабря 2027 года", "до 31 ноября 2027 года", good + " или до полного исполнения"):
            self.assertIn("term", guard(row, {"term": other}, {}))

    def test_next_day_must_survive_in_term_or_trigger(self):
        attrs = dict(term="Не позднее 20 рабочих дней", trigger="Со дня, следующего за днём поступления документа о приёмке")
        row = dict(status="stated", attributes=attrs)
        event = "день поступления документа о приёмке"
        self.assertIn("trigger", guard(row, dict(attrs, trigger=event), {}))
        self.assertFalse(guard(row, dict(term="20 рабочих дней, следующих за днем поступления документа",
                                         trigger=event), {}))
        row = dict(status="stated", attributes={"accrual": "За каждый день со следующего дня"})
        self.assertIn("accrual", guard(row, {"accrual": "За каждый день"}, {}))

    def test_sections_and_fractions(self):
        row = dict(status="stated", attributes={"term": "С подписания акта"})
        self.assertFalse(guard(row, {"term": "С подписания акта согласно разделу 6 договора"}, {}))
        self.assertIn("term", guard(row, {"term": "Через 6 дней согласно разделу 6"}, {}))
        row = dict(status="stated", attributes={"amount_or_rate": "1/300 ключевой ставки ЦБ РФ на день уплаты пени"})
        self.assertFalse(guard(row, {"amount_or_rate": "Одна трёхсотая действующей на дату уплаты пеней ключевой ставки Центрального банка Российской Федерации"}, {}))
        self.assertIn("amount_or_rate", guard(row, {"amount_or_rate": "1/100 ключевой ставки ЦБ РФ"}, {}))
