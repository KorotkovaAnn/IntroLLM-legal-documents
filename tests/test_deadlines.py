"""Проверка сроков без обращения к серверу модели."""
import json
import unittest
from unittest.mock import patch

from langchain_core.runnables import RunnableLambda

from backend.common.table_cells import legacy_cell_offsets
from backend.fields.deadlines import explicit_deadlines, service_events, staged_deliveries, settlements, batch_deliveries
from backend.fields.extractor import extract_fields, prepare_extraction
from backend.fields.field_schemas import Deadlines
from backend.fields.field_tasks import task_contexts

from eval.common import GOLD, ROOT
from eval.fields.runner import run_document

HEADER = ("Начало поставки товара | Окончание поставки товара | "
          "Окончание поставки товара (включая срок поставки, срок приемки и срок оплаты)")
DATES = "01.03.2027\n05.03.2027\n22.04.2027"


def stage(n, dates=DATES):
    return f"{n} этап\n{HEADER}\n{dates}\n"


def clause(text, cid="app1", start=0):
    return dict(id=cid, section=None, number=None, text=text, start=start, end=start + len(text))


class DeadlineTests(unittest.TestCase):
    def test_calendar_period_and_payments_surviving_expiry(self):
        text = ("Договор вступает в силу с момента подписания и действует с 01.01.2027 года "
                "до 30.06.2027 года (включительно), а в части расчетов - до полного исполнения обязательств Сторонами.")
        rows = explicit_deadlines("validity", clause(text, "9.1"))
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[1].term, "до 30.06.2027 года (включительно)")
        self.assertTrue(rows[2].term.startswith("с 01.01.2027"))
        self.assertTrue(rows[3].term.startswith("в части расчетов"))
        for end in ("30.06.2026", "31.06.2027"):
            self.assertFalse(explicit_deadlines("validity", clause(text.replace("30.06.2027", end), "9.1")))

    def test_payment_event_and_negative_advance(self):
        advance = explicit_deadlines("payment", clause("Авансовый платеж не предусмотрен.", "2.1"))
        self.assertEqual(advance[0].term, "не предусмотрен")
        self.assertFalse(explicit_deadlines("payment", clause("Аванс не предусмотрен, кроме первого этапа.", "2.1")))
        for event in ("списания денежных средств со счета Заказчика", "поступления денежных средств на счет Поставщика"):
            text = "Обязательства Заказчика по оплате считаются исполненными с момента " + event + "."
            [row] = explicit_deadlines("payment", clause(text, "2.2"))
            self.assertEqual(row.term, "с момента " + event)

    def test_service_application_branches_and_fallback(self):
        text = ("Исполнитель обязан выделить специалиста в день принятия заявки, если заявка принята в первой половине дня "
                "и не позднее следующего рабочего дня, если заявка принята во второй половине дня.\n"
                "Исполнитель обязан оказать услугу в срок не более 4 рабочих дней после поступления заявки.")
        first, second, work = service_events(clause(text))
        self.assertNotEqual(first.trigger, second.trigger)
        self.assertEqual(work.term, "не более 4 рабочих дней")
        self.assertTrue(all(x.term in x.sources[0].quote for x in (first, second, work)))
        self.assertFalse(service_events(clause(text + "\nПри аварии срок сокращается до 2 дней.")))

    def test_signature_and_completion_are_distinct_events_in_one_clause(self):
        text = ("Договор вступает в силу со дня подписания сторонами. Срок исполнения договора сторонами: "
                "45 календарных дней c даты начала исполнения договора.")
        context = {"8.1": clause(text, "8.1")}
        plan = [(task, "", context) for task in ("validity", "performance")]
        _, facts, traces, batches = prepare_extraction("deadlines", plan)
        self.assertFalse(batches)
        self.assertEqual([r["task"] for r in traces], ["validity", "performance"])
        start, end = [f["attributes"] for f in facts]
        self.assertEqual((start["category"], start["term"]), ("Действие договора", "со дня подписания сторонами"))
        self.assertEqual((end["category"], end["term"]), ("Исполнение", "45 календарных дней"))
        self.assertIn("начала исполнения", end["trigger"])
        self.assertFalse(explicit_deadlines("validity", clause(text + " Оплата в течение 2 дней.")))

    def test_work_dates_require_an_unambiguous_role_from_the_same_section(self):
        role = "Подрядчик вправе досрочно выполнить работы."
        context = {"6.4": clause(role, "6.4"), "4.1": clause(role.replace("Подрядчик", "Исполнитель"), "4.1")}
        for action in ("Начало", "Окончание"):
            part = clause(action + " срока выполнения работ: 3 рабочих дня с даты заключения договора.", "6.2")
            [row] = explicit_deadlines("performance", part, context)
            self.assertEqual((row.action, row.party, row.term), (action + " работ", "Подрядчик", "3 рабочих дня"))
            self.assertEqual([s.clause_id for s in row.sources], ["6.2", "6.4"])
            self.assertFalse(explicit_deadlines("performance", part, {}))
            mixed = {**context, "6.5": clause("Исполнитель обязан выполнить работы.", "6.5")}
            self.assertFalse(explicit_deadlines("performance", part, mixed))

    def test_acceptance_and_correction_have_separate_parties_and_triggers(self):
        text = ("Не позднее 12 (двенадцати) рабочих дней после получения от Подрядчика документов, "
                "указанных в договоре, Заказчик рассматривает результаты и осуществляет приёмку выполненных работ "
                "либо направляет подписанный документ о приёмке или мотивированный отказ. "
                "В случае получения мотивированного отказа от Заказчика Подрядчик обязуется в срок, "
                "установленный в нём, но не позднее 4 календарных дней, устранить недостатки.")
        accept, fix = explicit_deadlines("acceptance", clause(text, "2.3"))
        self.assertEqual((accept.party, fix.party), ("Заказчик", "Подрядчик"))
        self.assertIn("12 (двенадцати) рабочих дней", accept.term)
        self.assertIn("4 календарных дней", fix.term)
        self.assertNotEqual(accept.trigger, fix.trigger)
        self.assertFalse(explicit_deadlines("acceptance", clause(text + " Кроме первого этапа.", "2.3")))

    def test_service_period_and_defects_are_separate_and_keep_their_sources(self):
        period = "Начало оказания услуг – с даты подписания договора. Окончание оказания услуг – 28 февраля 2027 года."
        text = (period + " Устранение недостатков оказанных услуг производится Исполнителем в срок не более "
                "9-х рабочих дней со дня направления ему акта выявленных несоответствий по адресу электронной почты.")
        subject = clause("Исполнитель обязуется оказать услуги по ремонту.", "1.1")
        context = {"1.1": subject, "7": clause(text, "7")}
        _, facts, traces, _ = prepare_extraction("deadlines", [("performance", "", context)])
        self.assertEqual([(t["task"], t["candidate_ids"]) for t in traces],
                         [("performance", ["7", "1.1"]), ("acceptance", ["7"])])
        service, remedy = [f["attributes"] for f in facts]
        self.assertIn("подписания", service["term"])
        self.assertIn("28 февраля 2027 года", service["term"])
        self.assertEqual(remedy["term"], "не более 9-х рабочих дней")
        self.assertIn("Направление акта", remedy["trigger"])
        [duplicate] = service_events(clause(period), {service["term"]})
        self.assertEqual(duplicate.term, service["term"])
        self.assertFalse(service_events(clause(period.replace("28", "21")), {service["term"]}))
        for other in (text.replace("28", "31"), text + " Оплата в течение 3 дней.", text.replace("направления", "получения")):
            self.assertFalse(explicit_deadlines("performance", clause(other, "7"), context))

    def test_schedule_sources_and_order(self):
        text = "График поставки\n" + stage(1) + stage(2, DATES.replace("2027", "2028")) + "Поставщик"
        with patch("backend.fields.extractor.get_model", side_effect=AssertionError("Вызов модели")):
            card = extract_fields([clause(text, start=6)], groups=["deadlines"])
        self.assertEqual(list(card["groups"]), ["deadlines"])
        group = card["groups"]["deadlines"]
        self.assertEqual(group["requests"][0]["method"], "table")
        self.assertEqual([f["attributes"]["term"] for f in group["facts"]],
                         ["С 01.03.2027 по 05.03.2027", "По 22.04.2027",
                          "С 01.03.2028 по 05.03.2028", "По 22.04.2028"])
        for f in group["facts"]:
            self.assertEqual(("шапка " + text)[f["start"]:f["end"]], f["quote"])
            self.assertIn(f["quote"][0], f["attributes"]["action"])

    def test_glued_quantities_require_confirmed_doc_boundaries(self):
        text = "График поставки\n" + stage(1, DATES.replace("\n", "") + "26") + "Поставщик"
        raw = ("\x07" + DATES.replace("\n", "\x07") + "\x07\x0726").encode("utf-16le")
        self.assertFalse(staged_deliveries(clause(text), []))
        offsets = legacy_cell_offsets(raw, text)
        items = staged_deliveries(clause(text), offsets)
        self.assertEqual(len(items), 2)
        self.assertTrue(items[1][1]["quote"].endswith("22.04.2027"))
        self.assertFalse(legacy_cell_offsets(raw, text + text))
        self.assertFalse(legacy_cell_offsets(raw, text.replace("22.04", "23.04")))

    def test_invalid_last_stage_defers_entire_table_to_model(self):
        for other in (stage(3), stage(2, DATES[:-10]), stage(2, DATES.replace("01.03", "31.02")),
                      stage(2, DATES.replace("01.03", "09.03")), stage(2, DATES + "26"),
                      stage(2).replace("приемки", "хранения"), stage(2, DATES + "\n01.06.2028")):
            with self.subTest(other=other):
                text = "График поставки\n" + stage(1) + other + "Поставщик"
                with patch("backend.fields.extractor.get_model") as model:
                    model.return_value.with_structured_output.return_value = RunnableLambda(lambda _: Deadlines(records=[]))
                    group = extract_fields([clause(text)], groups=["deadlines"])["groups"]["deadlines"]
                self.assertEqual([r["method"] for r in group["requests"]], ["llm"])
                self.assertFalse(group["facts"])

    def test_settlement_separates_due_date_and_debit(self):
        text = ("Срок оплаты по каждому этапу – в течение 12 календарных дней с даты подписания "
                "Заказчиком документа о приёмке. Датой оплаты считается дата списания денежных средств со счёта Заказчика.")
        rows = settlements({"2.2": clause(text, "2.2")})
        self.assertEqual([r.term for r in rows], ["в течение 12 календарных дней",
                                                "дата списания денежных средств со счёта Заказчика"])
        self.assertIsNone(rows[1].trigger)
        self.assertFalse(settlements({"2.2": clause(text + " Условие не применяется при авансе.", "2.2")}))
        self.assertFalse(settlements({"2.2": clause(text.replace("Заказчиком", "Исполнителем"), "2.2")}))

    def test_calendar_requires_correct_reference(self):
        app = clause("Приложение № 7. Календарный план. Поставка товара осуществляется партиями "
                     "с даты заключения договора по 01.06.2028 по заявкам Заказчика в течение 3 рабочих дней "
                     "с момента подачи заявки. Поставщик", "app7")
        link = "Поставка осуществляется партиями в соответствии с календарным планом (Приложение № 7)."
        for number, expected in (("7", 2), ("8", 0)):
            rows = batch_deliveries({"3.1": clause(link.replace("7", number), "3.1"), "app7": app})
            self.assertEqual(len(rows), expected)
            if rows:
                self.assertEqual(rows[1].term, "в течение 3 рабочих дней")

    def test_eis_and_acceptance_decisions_have_separate_contexts(self):
        clauses = [clause("Поставщик в день поставки формирует документ о приемке.", "4.1"),
                   clause("Датой поступления Заказчику документа о приемке считается дата размещения.", "4.2"),
                   clause("Приемка поставленного товара по количеству производится в течение 3 дней.", "4.3")]
        tasks = {k: list(group) for k, _, group in task_contexts("deadlines", clauses, set())}
        self.assertEqual(tasks["documents"], ["4.1", "4.2"])
        self.assertEqual(tasks["inspection"], ["4.3"])

    @unittest.skipUnless(GOLD.is_file(), "Нет разметки")
    def test_local_deadlines_without_generated_records(self):
        data = json.loads(GOLD.read_bytes())
        folder = ROOT / data["source_dir"]
        with patch("backend.fields.extractor.get_model") as model:
            model.return_value.with_structured_output.return_value = RunnableLambda(lambda _: Deadlines(records=[]))
            for doc in data["documents"]:
                if not (folder / doc["filename"]).exists():
                    continue
                with self.subTest(doc=doc["id"]):
                    g = run_document(doc, folder, False, groups=["deadlines"])["deadlines"]
                    self.assertEqual(g["retrieval"]["retrieved"], g["counts"]["expected"])
                    self.assertFalse(g["counts"]["review_facts"])
                    if doc["id"] in {"D01", "D02"}:
                        self.assertGreaterEqual(g["counts"]["predicted"], {"D01": 5, "D02": 12}[doc["id"]])
                        self.assertTrue(all(i["source_overlap"] for i in g["items"] if i.get("prediction")))
                    if doc["id"] == "D02":
                        stages = [i for i in g["items"] if i["id"].split("-")[-1].startswith(("delivery", "stage"))
                                  and i["id"][-1].isdigit()]
                        self.assertEqual(len(stages), 10)
                        self.assertTrue(all(i["outcome"] == "exact" for i in stages))
