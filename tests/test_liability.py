"""Проверки независимых условий ответственности и двух групп в одном прогоне."""
import unittest
from unittest.mock import patch

from langchain_core.runnables import RunnableLambda

from backend.common.segment import segment_text
from backend.fields.extractor import extract_fields
from backend.fields.field_schemas import Deadlines, Liability
from backend.fields.field_tasks import task_contexts
from backend.fields.liability import explicit_sanctions

from eval.common.normalization import canonical


def clause(cid, text):
    return dict(id=cid, section=None, text=text, start=0, end=len(text))


FINE = ("За каждый факт неисполнения Заказчиком обязательств, предусмотренных контрактом, "
        "за исключением просрочки исполнения обязательств, предусмотренных контрактом, "
        "Поставщик вправе взыскать с Заказчика штраф в размере: "
        "а) 2 300 рублей, если цена контракта не превышает 4 млн. рублей; "
        "б) 6 000 рублей, если цена контракта составляет от 4 млн. рублей до 8 млн. рублей (включительно); "
        "в) 15 000 рублей, если цена контракта превышает 8 млн. рублей.")
CAP = ("Общая сумма начисленных штрафов за ненадлежащее исполнение Заказчиком обязательств, "
       "предусмотренных Контрактом, не может превышать цену Контракта.")
PENALTY = ("Пеня начисляется за каждый день просрочки исполнения Заказчиком обязательства, "
           "предусмотренного Контрактом, начиная со дня, следующего после дня истечения установленного "
           "Контрактом срока исполнения обязательства, в размере 1/150 действующей на дату уплаты пеней "
           "ключевой ставки Центрального банка Российской Федерации от неуплаченной в срок суммы.")


class LiabilityTests(unittest.TestCase):
    def test_explicit_debtor_and_deadline_for_a_demand(self):
        text = ("В случае просрочки оплаты Заказчик уплачивает Исполнителю неустойку в размере "
                "1/150 действующей на день уплаты неустойки ключевой ставки ЦБ РФ от суммы долга "
                "за каждый день просрочки. Требование об оплате неустойки Исполнитель направляет "
                "не позднее 20 рабочих дней со дня выявления просрочки.")
        [(_, record)] = list(explicit_sanctions({"3": clause("3", text)}))
        self.assertEqual(record.party, "Заказчик")
        self.assertIn("1/150", record.amount_or_rate)
        self.assertIn("20 рабочих дней", record.limits)
        self.assertEqual(record.basis, "суммы долга")
        self.assertFalse(list(explicit_sanctions({"3": clause("3", text.replace("1/150", "1/0"))})))

    def test_debtor_is_the_object_of_the_demand(self):
        text = ("За несвоевременное уведомление, в срок менее чем за 12 дней, "
                "Поставщик вправе предъявить Заказчику требование об уплате штрафа в размере 25 000 рублей.")
        [(_, record)] = list(explicit_sanctions({"3": clause("3", text)}))
        self.assertEqual(record.party, "Заказчик")
        self.assertEqual(record.amount_or_rate, "25000 руб.")
        self.assertIn("12 дней", record.limits)

    def test_security_uses_the_referenced_section_and_role_only(self):
        text = ("Предоставить новое обеспечение. За каждый день просрочки исполнения Заказчиком обязательства "
                "начисляется пеня в размере, определенном в соответствии со статьей 4 контракта.")
        sections = {"2.1": clause("2.1", text), "4.1": clause("4.1", PENALTY),
                    "5.1": clause("5.1", PENALTY.replace("1/150", "1/200"))}
        record = dict(explicit_sanctions(sections))["2.1"]
        self.assertEqual([s.clause_id for s in record.sources], ["2.1", "4.1"])
        self.assertIn("1/150", record.amount_or_rate)
        sections["4.2"] = clause("4.2", PENALTY.replace("1/150", "1/250"))
        self.assertNotIn("2.1", dict(explicit_sanctions(sections)))

    def test_bullet_tiers_and_individual_bounds_are_not_interchangeable(self):
        bullets = FINE.replace("а)", "-").replace("б)", "-").replace("в)", "-")
        bounded = ("За каждый факт неисполнения Заказчиком обязательств, за исключением просрочки, "
                   "размер штрафа устанавливается в размере 2 процента цены контракта, "
                   "но не более 8 тыс. рублей и не менее 2 тыс. рублей.")
        records = dict(explicit_sanctions({"3.1": clause("3.1", bullets), "3.2": clause("3.2", bounded),
                                           "3.3": clause("3.3", CAP)}))
        self.assertIn("15 000 руб.", records["3.1"].amount_or_rate)
        self.assertIn("от 2 000 до 8 000", records["3.2"].amount_or_rate)
        self.assertIn("Общая сумма", records["3.2"].limits)
        self.assertFalse(list(explicit_sanctions({"3": clause("3", bounded.replace("8 тыс.", "1 тыс."))})))

    def test_thresholds_form_one_record_and_limit_is_party_specific(self):
        context = {"8.1": clause("8.1", FINE), "8.2": clause("8.2", CAP.replace("Заказчиком", "Поставщиком")),
                   "8.3": clause("8.3", CAP), "9.1": clause("9.1", CAP)}
        [(cid, fact)] = list(explicit_sanctions(context))
        self.assertEqual(cid, "8.1")
        self.assertEqual(fact.party, "Заказчик")
        self.assertEqual([s.clause_id for s in fact.sources], ["8.1", "8.3"])
        self.assertEqual(fact.amount_or_rate, "До 4 млн руб. — 2 300 руб., от 4 до 8 млн — 6 000 руб., свыше 8 млн — 15 000 руб.")
        context.pop("8.3")
        self.assertIsNone(next(explicit_sanctions(context))[1].limits)

    def test_ambiguous_or_partial_scale_is_not_returned(self):
        for text in [FINE.replace("от 4", "от 5"), FINE.split("в) 15")[0], FINE.replace("б) 6", "д) 6"),
                     FINE.replace("6 000", "___"), FINE + " Применяется отдельное ограничение."]:
            with self.subTest(text=text):
                self.assertFalse(list(explicit_sanctions({"5.1": clause("5.1", text)})))

    def test_penalty_uses_printed_rate_and_debtor(self):
        def read(text):
            return list(explicit_sanctions({"8.1": clause("8.1", text)}))
        [(_, fact)] = read(PENALTY)
        self.assertEqual(fact.party, "Заказчик")
        self.assertTrue(fact.amount_or_rate.startswith("1/150 "))
        self.assertFalse(read(PENALTY.replace("1/150", "1/0")))
        self.assertFalse(read(PENALTY.replace("следующего после дня", "в день")))
        self.assertFalse(read(PENALTY + " Но не более 5 процентов."))
        self.assertEqual(canonical("amount_or_rate", "одной трёхсотой"), "1/300")

    def test_setoff_includes_related_deadline(self):
        clauses = [clause("8.1", "Неустойка уплачивается подрядчиком в пятидневный срок после получения требования."),
                   clause("8.2", "Заказчик производит оплату за вычетом неоплаченной неустойки.")]
        tasks = {k: list(subset) for k, _, subset in task_contexts("liability", clauses, set())}
        self.assertEqual(tasks["setoff"], ["8.2", "8.1"])
        self.assertFalse(any("8.2" in ids for k, ids in tasks.items() if k != "setoff"))

    def test_two_groups_validate_quotes_only_against_their_own_clauses(self):
        payment = "2.1. Заказчик оплачивает товар в течение 7 рабочих дней."
        fine = "8.1. Поставщик уплачивает штраф за нарушение упаковки."
        text = payment + "\n" + fine

        def structured(schema, *, method):
            self.assertEqual(method, "json_schema")
            if schema is Deadlines:
                record = dict(category="Оплата", action="Оплата товара", party="Заказчик",
                              term="7 рабочих дней", trigger=None, day_type="рабочие",
                              sources=[dict(clause_id="2.1", quote=payment)])
            else:
                self.assertIs(schema, Liability)
                # Цитата существует в договоре, но этот пункт не передавался для проверки штрафов.
                record = dict(party="Поставщик", breach="Нарушение упаковки", consequence="Штраф",
                              amount_or_rate=None, basis=None, accrual=None, limits=None,
                              sources=[dict(clause_id="2.1", quote=payment)])
            return RunnableLambda(lambda _: schema(records=[record]))

        with patch("backend.fields.extractor.get_model") as model:
            model.return_value.with_structured_output.side_effect = structured
            groups = extract_fields(segment_text(text), groups=["deadlines", "liability"])["groups"]

        self.assertEqual(set(groups), {"deadlines", "liability"})
        deadlines, liability = groups["deadlines"], groups["liability"]
        self.assertEqual(deadlines["candidate_ids"], ["2.1"])
        self.assertEqual(liability["candidate_ids"], ["8.1"])
        self.assertEqual(deadlines["status"], "found")
        [fact] = deadlines["facts"]
        self.assertEqual(text[fact["start"]:fact["end"]], payment)
        self.assertEqual(liability["status"], "unverified")
        self.assertFalse(liability["facts"])
        [review] = liability["review_facts"]
        self.assertTrue(review["review_reason"])
        self.assertNotIn("start", review["sources"][0])
