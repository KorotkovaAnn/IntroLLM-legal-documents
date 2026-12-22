import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from eval.common.io_utils import load, save
from eval.rag import judge as rag_judge
from eval.rag import runner as rag
from eval.rag.evidence import evidence_error, in_answer, party_aliases
from eval.rag.metrics import score


def response(**verdict):
    reply = Mock()
    reply.json.return_value = {"choices": [{"finish_reason": "stop",
                                           "message": {"content": json.dumps(verdict)}}]}
    return reply


def fact(*evidence, status="full"):
    return dict(evidence=list(evidence), reason="проверка", status=status)


def question(*claims):
    return dict(id="q", question="Каковы условия?", history=[], forbidden_claims=[],
                kind="fact", answerability="full",
                required_claims=[dict(id=f"x{i}", claim=c, evidence_sets=[]) for i, c in enumerate(claims)])


def answer(*texts):
    return dict(parts=[dict(text=t, sources=[]) for t in texts])


class EvidenceTest(unittest.TestCase):
    def test_literal_excerpt_boundaries(self):
        self.assertTrue(in_answer("со счёта заказчика", ["Со счета\nЗаказчика."]))
        self.assertTrue(in_answer("20", ["120 или 20 дней"]))
        for text in ("120", "20.05.2026", "20:30", "1/20", "20 000", "20,2", "-20", "20%"):
            with self.subTest(text=text):
                self.assertFalse(in_answer("20", [text]))
        self.assertFalse(in_answer("7 рабочих дней", ["7 рабочих", "дней"]))
        self.assertFalse(in_answer("...", ["..."]))
        self.assertFalse(in_answer("акт", ["контракт"]))

    def test_aliases_and_gap(self):
        aliases = party_aliases(dict(fields=[dict(group="parties", accepted_names=[
            "Учреждение «Областная клиническая больница»", "ГБУЗ ЯО «ОКБ»"])]))
        proof = ['Получатель — ГБУЗ ЯО "ОКБ".']
        self.assertIsNone(evidence_error("Заказчик — ГБУЗ ЯО «Областная клиническая больница».",
                                         proof, proof, aliases))
        self.assertEqual(evidence_error("АО «БИОПРЕПАРАТ».", proof, proof, aliases), "missing_name")
        gap = "Вид дней не уточнён."
        self.assertEqual(evidence_error(gap, ["10 дней"], ["10 дней"], {}), "missing_explicit_gap")
        self.assertIsNone(evidence_error(gap, ["тип дней не указан"], ["Тип дней не указан."], {}))
        for text in ("Заплатить не позднее 13 мая.", "Оплата без НДС."):
            self.assertEqual(evidence_error("Дата платежа не указана.", [text], [text], {}), "missing_explicit_gap")

    def test_duration_and_article(self):
        for text in ("двадцати рабочих дней", "20 (двадцати) рабочих дней", "20 раб. дн.", "20 дней. Дни рабочие"):
            self.assertIsNone(evidence_error("20 рабочих дней", [text], [text], {}))
        for text in ("20 дней", "20 календарных дней", "120 рабочих дней", "Срок работ 20 дней",
                     "20 календарных дней для ответа, 5 рабочих дней для исправлений"):
            self.assertEqual(evidence_error("20 рабочих дней", [text], [text], {}), "missing_duration")
        self.assertIsNone(evidence_error("в порядке статьи 95", ["ст. 95"], ["ст. 95"], {}))
        self.assertEqual(evidence_error("в порядке статьи 95", ["ст. 195"], ["ст. 195"], {}), "missing_article")


class JudgeTest(unittest.TestCase):
    def check(self, q, result, checks, conflict="", retry=None, **kwargs):
        self.client = Mock()
        self.client.post.side_effect = [
            response(checks=checks, contradiction_evidence=conflict, contradiction=bool(conflict)),
            *([response(checks=retry, contradiction_evidence="", contradiction=False)] if retry else []),
            response(checks=[dict(reason="ok", ok=True) for _ in result["parts"]]),
        ]
        return rag_judge.evaluate(self.client, "mock", q, result, {}, **kwargs)

    def test_time_cannot_confirm_supplier_even_with_reversed_checks(self):
        q = question("ООО «Яртек Медикал».", "С 8 до 14 по рабочим дням.")
        text = "В рабочие дни с 8.00 до 14.00"
        result = self.check(q, answer(text), {"x1": fact("A1"), "x0": fact("A1")})
        self.assertEqual(result["facts"], [False, True])
        self.assertEqual(result["fact_checks"]["x0"]["error"], "missing_name")
        payload = self.client.post.call_args_list[0].kwargs["json"]
        keys = payload["response_format"]["json_schema"]["schema"]["properties"]["checks"]
        self.assertEqual(keys["required"], ["x0", "x1"])
        self.assertFalse(keys["additionalProperties"])

    def test_missing_and_invented_excerpts_do_not_count(self):
        q = question("Сведения о платеже отсутствуют.")
        for item in [fact(), fact("Сведения о платеже отсутствуют."), fact("A42")]:
            result = self.check(q, answer("Дата оплаты — день списания."), {"x0": item}, retry={"x0": item})
            self.assertEqual(result["facts"], [False])
            self.assertEqual(result["fact_checks"]["x0"]["error"], "missing_evidence")
        with self.assertRaisesRegex(ValueError, "Идентификаторы"):
            self.check(q, answer("ответ"), {"wrong": fact("ответ")})

    def test_partial_and_multiple_excerpts(self):
        q = question("Провести переговоры и направить письменную претензию.")
        piece = "Направить письменную претензию"
        result = self.check(q, answer(piece), {"x0.1": fact("A1"), "x0.2": fact("A1")})
        self.assertEqual(result["facts"], [False])
        self.assertEqual(result["fact_checks"]["x0"]["status"], "partial")
        both = self.check(q, answer("Провести переговоры", piece), {"x0.1": fact("A1"), "x0.2": fact("A2")})
        self.assertEqual(both["facts"], [True])
        one = self.check(q, answer("Провести переговоры и направить письменную претензию."),
                         {"x0.1": fact("A1"), "x0.2": fact("A1")})
        self.assertEqual(one["facts"], [True])

    def test_reference_retry_only_for_broken_ids(self):
        q = question("Отсчёт со следующего дня.", "Предельный срок — 20 рабочих дней.")
        text = "Проверка производится в течение двадцати рабочих дней."
        result = self.check(q, answer("Считаем со следующего дня. " + text),
                            {"x0": fact("A1"), "x1": fact("[]")}, retry={"x1": fact("A2")})
        self.assertEqual(result["facts"], [True, True])
        self.assertEqual(result["fact_checks"]["x1"]["evidence"], [text])
        payload = self.client.post.call_args_list[1].kwargs["json"]
        self.assertEqual(list(json.loads(payload["messages"][1]["content"])["required"]), ["x1"])
        self.assertEqual(payload["response_format"]["json_schema"]["schema"]["$defs"]["FactCheck"]
                         ["properties"]["evidence"]["items"]["enum"], ["A1", "A2"])

    def test_existing_but_incomplete_link_is_rechecked_only_if_other_proof_exists(self):
        q = question("Просрочка свыше 5 рабочих дней.", "Отказ возможен.")
        reply = answer("Да, достаточно. Отказ возможен при просрочке более 5 рабочих дней.")
        first = {"x0": fact("A1"), "x1": fact("A2")}
        result = self.check(q, reply, first, retry={"x0": fact("A1", "A2")})
        self.assertEqual(result["facts"], [True, True])
        self.assertEqual(result["fact_checks"]["x0"]["retry_detail"]["error"], "missing_duration")
        self.assertFalse(result["fact_checks"]["x1"]["retried"])
        payload = self.client.post.call_args_list[1].kwargs["json"]
        self.assertEqual(list(json.loads(payload["messages"][1]["content"])["required"]), ["x0"])
        # Повторный неполный выбор нельзя исправить автоматически текстом другого события.
        bad = self.check(q, reply, first, retry={"x0": fact("A1")})
        self.assertEqual(bad["facts"], [False, True])
        no_alternative = self.check(q, answer("Да, достаточно. Отказ возможен через 5 календарных дней."), first)
        self.assertFalse(no_alternative["fact_checks"]["x0"]["retried"])
        self.assertFalse(no_alternative["facts"][0])

    def test_support_uses_only_own_part_and_citations(self):
        client = Mock()
        client.post.side_effect = [
            response(checks={"x0": fact("A1")}, contradiction_evidence="", contradiction=False),
            response(checks=[dict(reason="подтверждено", ok=True)]),
            response(checks=[dict(reason="не подтверждено", ok=False)]),
        ]
        clauses = {"1": dict(text="Поставка до 01.04.", start=0), "2": dict(text="Оплата до 01.05.", start=50)}
        parts = [dict(text=c["text"], sources=[dict(clause_id=cid, start=c["start"],
                      end=c["start"]+len(c["text"]), quote=c["text"])]) for cid, c in clauses.items()]
        parts.append(dict(text="Номер поручения не найден.", kind="not_found", sources=[]))
        verdict = rag_judge.evaluate(client, "mock", question("Поставка до 01.04."), dict(parts=parts), clauses)
        self.assertEqual(verdict["supported"], [True, False, False])
        checks = [json.loads(c.kwargs["json"]["messages"][1]["content"]) for c in client.post.call_args_list[1:]]
        self.assertEqual(len(checks), 2)
        for i, data in enumerate(checks):
            self.assertEqual(data["text"], parts[i]["text"])
            self.assertEqual(data["quotes"], [dict(clause=str(i+1), text=parts[i]["text"])])
            self.assertNotIn("required", data)

    def test_quantity_pair_counts_only_once_and_cannot_reuse_wrong_number(self):
        q = question("По бюджету 120 шт., по фонду 1 800 шт.", "Суммарно 1 920 шт.")
        reply = answer("Бюджет — 120 шт. Фонд — 1 800 шт. Итого 1 920 шт.")
        checks = {"x0.1": fact("A1"), "x0.2": fact("A2"), "x1": fact("A3")}
        self.assertEqual(self.check(q, reply, checks)["facts"], [True, True])
        checks["x0.2"] = fact("A1")
        result = self.check(q, reply, checks)
        self.assertEqual(result["facts"], [False, True])
        self.assertEqual(result["fact_checks"]["x0"]["error"], "missing_quantity")

    def test_shared_missing_data_condition(self):
        q = question("В тексте не установлены дата платежа и номер поручения.")
        verdict = self.check(q, answer("Дата платежа не указана."),
                             {"x0.1": fact("A1"), "x0.2": fact(status="missing")})
        self.assertEqual(verdict["facts"], [False])
        self.assertEqual(verdict["fact_checks"]["x0"]["status"], "partial")

    def test_contradiction_blocks_correctness_even_with_complete_facts(self):
        q = question("Оплата через 7 рабочих дней")
        reply = answer("Оплата через 7 рабочих дней", "Оплата через 14 рабочих дней")
        checks = {"x0": fact("A1")}
        result = self.check(q, reply, checks, "A2")
        counts, info = score(dict(top6=[], context=[], answer=reply, judge=result), q, {})
        self.assertEqual(counts["found"], 1)
        self.assertFalse(info["correct"])
        with self.assertRaisesRegex(ValueError, "противоречие"):
            self.check(q, reply, checks, "10 рабочих дней")

    def test_echoes_and_empty_answers(self):
        q = question("7 рабочих дней")
        for reply in (answer(), answer(q["question"]), answer("  ")):
            self.assertEqual(self.check(q, reply, {})["facts"], [False])
            self.client.post.assert_not_called()
        result = self.check(q, answer("Срок 7 рабочих дней? Нужны подробности."), {"x0": fact("A2")})
        self.assertEqual(result["facts"], [False])
        payload = self.client.post.call_args_list[0].kwargs["json"]
        self.assertEqual(json.loads(payload["messages"][1]["content"])["answer"], {"A2": "Нужны подробности."})


class RejudgeTest(unittest.TestCase):
    def test_rejudge_copies_only_generation_and_does_not_call_chat(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "old"
            source.mkdir()
            gold = root / "gold.json"
            doc = dict(id="D", chat=[question("Срок 5 дней")], evidence={})
            save(gold, dict(documents=[doc]))
            meta = dict(gold=hashlib.sha256(gold.read_bytes()).hexdigest(), docs=["D"],
                        model="chat", generation="classic", judge="old")
            save(source / "run.json", meta)
            row = dict(id="q", top6=[], context=[], answer=answer("Пять дней"),
                       judge={"facts": [True]}, judge_error="old")
            save(source / "q.json", row)
            (source / "STOP").touch()
            with patch.object(rag, "RESULTS", root), patch.object(rag, "GOLD", gold), \
                    patch.object(rag.retrieval.Embedder, "configured") as embed, \
                    patch.object(rag.document_chat, "get_model") as chat, patch.object(rag, "collect") as collect, \
                    patch.object(rag_judge, "judge") as judge, patch("builtins.print"), \
                    patch("sys.argv", ["eval.rag", "--resume", str(source), "--rejudge", "--workers", "3"]):
                rag.main()
            embed.assert_not_called()
            chat.assert_not_called()
            collect.assert_not_called()
            folder, docs, workers = judge.call_args.args
            self.assertEqual((docs, workers), ([doc], 3))
            self.assertNotEqual(folder, source)
            self.assertEqual(load(folder / "q.json"), {k: v for k, v in row.items() if not k.startswith("judge")})
            self.assertFalse((folder / "STOP").exists())
            copied = load(folder / "run.json")
            self.assertEqual(copied["generation"], "classic")
            self.assertNotIn("judge", copied)
            self.assertEqual(load(source / "q.json"), row)
            self.assertEqual(load(source / "run.json"), meta)
            with patch.object(rag_judge, "model_settings", return_value=("", "old", None)):
                with self.assertRaisesRegex(ValueError, "rejudge"):
                    rag_judge.judge(source, docs, workers)

    def test_incomplete_run_and_changed_gold(self):
        with TemporaryDirectory() as tmp:
            source = Path(tmp)
            save(source / "run.json", dict(gold="a"))
            docs = [dict(chat=[question("срок")])]
            with self.assertRaisesRegex(ValueError, "разметки"):
                rag.copy_for_rejudge(source, docs, dict(gold="b"))
            with self.assertRaisesRegex(ValueError, "не завершена"):
                rag.copy_for_rejudge(source, docs, dict(gold="a"))
