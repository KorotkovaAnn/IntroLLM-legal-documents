"""Отбор и извлечение условий прекращения договора без сервера модели."""
import unittest
from unittest.mock import patch

from langchain_core.runnables import RunnableLambda

from backend.common.segment import segment_text
from backend.fields import extractor as engine
from backend.fields.termination import explicit_terminations, with_procedure


def context(*items):
    return {cid: dict(id=cid, section=None, text=text, start=0, end=len(text)) for cid, text in items}


class TerminationTests(unittest.TestCase):
    def test_mandatory_refusal_requires_the_parent_and_its_own_procedure(self):
        group = context(
            ("3", "Заказчик обязан:"),
            ("3.1", "Принять решение об одностороннем отказе от исполнения договора в случае, если товар не соответствует требованиям."),
            ("3.2", "В случае принятия решения об одностороннем отказе от исполнения договора заказчик с использованием единой информационной системы формирует решение об отказе, подписывает его и размещает в ЕИС."),
        )
        [(_, [rule])] = list(explicit_terminations(group))
        self.assertEqual(rule.method, "Обязательный односторонний отказ")
        self.assertIn("ЕИС", rule.procedure)
        self.assertEqual([s.clause_id for s in rule.sources], list(group))
        group["3"]["text"] = "Заказчик вправе:"
        self.assertFalse(list(explicit_terminations(group)))

    def test_force_majeure_does_not_create_a_unilateral_right(self):
        text = ("В случае возникновения обстоятельств непреодолимой силы Стороны вправе расторгнуть договор, "
                "и в этом случае ни одна из Сторон не вправе требовать возмещения убытков.")
        [(_, [rule])] = list(explicit_terminations(context(("1", text))))
        self.assertEqual(rule.initiator, "Стороны")
        self.assertIn("форс-мажоре", rule.method)
        self.assertFalse(list(explicit_terminations(context(("1", text.replace("Стороны вправе", "Заказчик вправе"))))))

    def test_refusal_procedure_and_consequences_are_independent(self):
        group = context(
            ("2", "Расторжение договора допускается по соглашению сторон, по решению суда, или в связи с "
                  "односторонним отказом стороны от исполнения договора в соответствии с гражданским законодательством РФ."),
            ("3", "При расторжении договора в одностороннем порядке по вине исполнителя, Заказчик вправе "
                  "предъявить требование об уплате неустоек и возмещении понесённых убытков."),
            ("4", "Решение стороны об одностороннем отказе от исполнения договора в течение двух рабочих дней "
                  "с даты принятия решения, направляется другой стороне по почте."),
        )
        [(_, methods), (_, [fault])] = list(explicit_terminations(group))
        any_party = with_procedure(methods[2], group)
        self.assertEqual(any_party.initiator, "Любая сторона")
        self.assertIn("двух рабочих дней", any_party.notice_period)
        self.assertIn("неустоек", fault.consequences)
        self.assertIsNone(with_procedure(fault, group).notice_period)

    def test_lists_keep_initiator_and_linked_procedure(self):
        for bullets in ("1) задержка на 5 дней. 2) отказ от замены.",
                        "1. задержка на 5 дней. 2. отказ от замены.",
                        "- задержка на 5 дней. - отказ от замены."):
            with self.subTest(bullets=bullets):
                group = context(
                    ("4.1", "Заказчик вправе:"),
                    ("4.1.1", "принять решение об одностороннем отказе от исполнения договора в случаях: " + bullets),
                    ("8.4", "Расторжение договора осуществляется в порядке статьи 22 договора."),
                )
                [(handled, records)] = list(explicit_terminations(group))
                self.assertEqual(handled, {"4.1.1"})
                self.assertEqual([r.grounds for r in records], ["задержка на 5 дней", "отказ от замены"])
                for r in records:
                    result = with_procedure(r, group)
                    self.assertEqual(result.initiator, "Заказчик")
                    self.assertIn("статьи 22", result.procedure)
                    self.assertEqual([s.clause_id for s in result.sources], ["4.1", "4.1.1", "8.4"])

    def test_unknown_role_and_broken_numbering_fall_back_to_model(self):
        text = "принять решение об одностороннем отказе от исполнения договора в случаях: 1) брак. 2) просрочка."
        for parent, provision in [("Стороны согласовали:", text), ("Заказчик вправе:", text.replace("2)", "3)"))]:
            self.assertFalse(list(explicit_terminations(context(("1", parent), ("1.1", provision)))))

    def test_titled_list_preserves_each_source_and_the_initiator(self):
        group = context(
            ("5.2", "Основания расторжения договора в связи с односторонним отказом от исполнения договора по инициативе Подрядчика:"),
            ("5.2.1", "Неоднократная просрочка оплаты Заказчиком."),
            ("5.2.2", "Заказчик отказался от приемки."),
            ("5.3", "Решение Стороны об одностороннем отказе от исполнения договора в течение двух рабочих "
                    "дней с даты принятия решения, направляется другой стороне почтой."),
        )
        [(handled, [record])] = list(explicit_terminations(group))
        self.assertEqual(handled, {"5.2", "5.2.1", "5.2.2"})
        result = with_procedure(record, group)
        self.assertEqual(result.initiator, "Подрядчик")
        self.assertIn("приемки", result.grounds)
        self.assertIn("двух рабочих дней", result.notice_period)
        self.assertIn("почтой", result.procedure)
        self.assertEqual({s.clause_id for s in result.sources}, set(group))
        self.assertIsNone(record.notice_period)
        group.update(context(("5.4", group["5.3"]["text"].replace("двух", "семи"))))
        self.assertIsNone(with_procedure(record, group).notice_period)

    def test_one_call_and_no_repair_of_fabricated_quote(self):
        group = context(
            ("9.1", "Расторжение договора допускается по соглашению сторон, по решению суда, "
                    "в случае одностороннего отказа стороны договора от исполнения договора."),
            ("9.2", "Расторжение договора осуществляется в порядке статьи 42 договора."),
        )
        record = engine.schema.Termination(method="Односторонний отказ", initiator="Любая сторона",
            grounds=None, procedure=None, notice_period=None, effective=None, consequences=None,
            sources=[engine.schema.Evidence(clause_id="9.1", quote="несуществующая фраза")])
        with patch.object(engine, "get_model") as model:
            model.return_value.with_structured_output.return_value = RunnableLambda(
                lambda _: engine.schema.Terminations(records=[record]))
            result = engine.extract_fields(list(group.values()), groups=["termination"])["groups"]["termination"]
        self.assertEqual(sum(r["method"] == "llm" for r in result["requests"]), 1)
        self.assertEqual([v["attributes"]["method"] for v in result["facts"]], ["Соглашение сторон", "Решение суда"])
        self.assertIsNone(result["review_facts"][0]["attributes"]["procedure"])

    def test_one_termination_call_survives_failure_in_liability(self):
        fine = "8.1. Поставщик уплачивает штраф за нарушение упаковки."
        right = "9.1. Заказчик вправе расторгнуть договор при отсутствии лицензии."
        procedure = "9.2. Расторжение договора осуществляется в порядке статьи 42 договора."
        text = "\n".join([fine, right, procedure])
        calls = []

        def structured(schema, *, method):
            def respond(prompt):
                calls.append(schema)
                if schema is engine.schema.Liability:
                    raise ValueError("Некорректный ответ по штрафам")
                self.assertIs(schema, engine.schema.Terminations)
                message = prompt.messages[-1].content
                self.assertIn(right, message)
                self.assertIn(procedure, message)
                self.assertNotIn(fine, message)
                return schema(records=[dict(
                    initiator="Заказчик", method="Расторжение", grounds="Отсутствие лицензии",
                    procedure="В порядке статьи 42 договора", notice_period=None, effective=None,
                    consequences=None, sources=[dict(clause_id="9.1", quote=right),
                                                dict(clause_id="9.2", quote=procedure)])])
            return RunnableLambda(respond)

        with patch.object(engine, "get_model") as model:
            model.return_value.with_structured_output.side_effect = structured
            groups = engine.extract_fields(segment_text(text), groups=["termination", "liability"])["groups"]

        self.assertCountEqual(calls, [engine.schema.Terminations, engine.schema.Liability])
        self.assertEqual(groups["liability"]["status"], "error")
        self.assertEqual(groups["liability"]["failed_tasks"], ["fines"])
        self.assertEqual(groups["termination"]["status"], "found")
        [fact] = groups["termination"]["facts"]
        self.assertEqual([(s["clause_id"], text[s["start"]:s["end"]]) for s in fact["sources"]],
                         [("9.1", right), ("9.2", procedure)])


if __name__ == "__main__":
    unittest.main()
