"""Черновики Classic из однозначных условий договора и проверенных диапазонов текста."""
import re

from ..fields import deadlines, liability


def _source(clause, quote=None):
    quote = quote or clause["text"].strip()
    start = clause["start"] + clause["text"].index(quote)
    return dict(clause_id=clause["id"], start=start, end=start + len(quote), quote=quote)


def _part(clause, text):
    return dict(text=text, sources=[_source(clause)])


_DECLARATION = re.compile(
    r'(?P<name>[А-ЯЁA-Z][^,;\n()«»"]{1,160}[«"][^»"\n]{1,150}[»"])'
    r'(?:\s*\((?P<short>[^()\n]{2,140})\))?,\s*именуем\w*\s+в дальнейшем\s+'
    r'[«"]?(?P<role>Заказчик|Поставщик|Покупатель)\b')


def _delivery_parties(clauses):
    preamble = next((c for c in clauses if c["id"] == "preamble"), None)
    if not preamble:
        return []
    declarations = list(_DECLARATION.finditer(preamble["text"]))
    if len(declarations) != 2 or sum(m["role"] == "Поставщик" for m in declarations) != 1:
        return []
    # Покупатель и фактический получатель могут различаться. Нужен пункт
    # о том, что поставщик поставляет товар именно этой стороне.
    buyer = next(m for m in declarations if m["role"] != "Поставщик")
    obligations = [c for c in clauses if re.search(r"поставщик обязуется.{0,160}постав", c["text"], re.I | re.S)
                   and re.search(rf'{buyer["role"]} обязуется.{{0,150}}принять', c["text"], re.I | re.S)
                   and not re.search(r"грузополучател|треть\w+ лиц", c["text"], re.I)]
    if len(obligations) != 1:
        return []
    parts = []
    for m in sorted(declarations, key=lambda match: match["role"] != "Поставщик"):
        label = "Поставщик" if m["role"] == "Поставщик" else f'{m["role"]}, принимающий товар,'
        name = m["short"] if m["short"] and re.search(r'[«"]', m["short"]) else m["name"]
        parts.append(dict(text=f"{label} — {name}.", sources=[_source(preamble, m[0]), _source(obligations[0])]))
    return parts


def _penalties(question, clauses):
    """По одному общему условию для каждой запрошенной стороны. Обеспечение — отдельный случай."""
    roles = [role for role in ("Заказчик", "Поставщик", "Исполнитель", "Подрядчик")
             if role.lower() in question]
    if not roles or re.search(r"обеспеч|гаранти|лицензи|банкрот|штраф|исключени", question):
        return []
    by_role = {}
    for c in clauses:
        item = liability.penalty(c, liability.body(c))
        if not item or item.party not in roles or item.breach != "Просрочка исполнения обязательства":
            continue
        if item.party in by_role:
            return []
        if "этап" in question and item.party != "Заказчик" and "этап" not in item.basis:
            return []
        role = item.party.lower()
        party = role[:-1] + "я" if role.endswith("ь") else role + "а"
        text = (f"Пеня для {party} — {item.amount_or_rate}. "
                f"База расчёта для {party} — {item.basis.lower()}. "
                f"Пеню начисляют {item.accrual.lower()}.")
        if item.limits:
            text = text.rstrip(".") + f", {item.limits.lower()}."
        by_role[item.party] = _part(c, text)
    if set(by_role) != set(roles):
        return []
    return [by_role[role] for role in roles]


def _inspection(clauses):
    rules = [(c, record) for c in clauses for record in deadlines.explicit_deadlines("inspection", c)
             if record.action == "Принять товар по количеству и качеству" and record.trigger]
    if len(rules) != 1:
        return []
    clause, rule = rules[0]
    text = ("День поступления документа о приёмке в срок проверки не входит. "
            f"Отсчёт начинается {rule.trigger.lower()}. "
            f"Заказчик должен принять товар по количеству и качеству {rule.term}.")
    return [_part(clause, text)]


def _payment(clauses):
    rules = [(c, item) for c in clauses for item in deadlines.settlements({c["id"]: c}) if item.trigger]
    if len(rules) != 1:
        return []
    clause, rule = rules[0]
    subject = "оплату поставленной партии товара" if rule.action == "Оплата партии" else "оплату каждого этапа"
    text = (f'Пункт {clause["id"]} регулирует {subject}. '
            f"Оплата производится {rule.term}. Событие для начала отсчёта — {rule.trigger.lower()}.")
    return [_part(clause, text)]


def _body(clause):
    return re.sub(r"^\d+(?:\.\d+)*\.?\s+", "", " ".join(clause["text"].split()))


def _procedure(question, clauses, scope):
    # Сохраняем вместе все действия и оговорки короткого пункта, включая соседний
    # пункт об основаниях отказа, если он однозначно относится к тому же разделу.
    if re.search(r"расторг|расторжен", question) and re.search(
            r"(?<!не )(?:только|исключительно) (?:по решению суда|через суд)", question):
        choices = [c for c in clauses if re.search(r"может быть расторгнут", c["text"], re.I)
                   and all(x in c["text"].lower() for x in ("соглашению сторон", "решению суда", "одностороннего отказа"))]
        if len(choices) != 1 or "суд" not in question:
            return []
        main = choices[0]
        related = [c for c in scope if c["id"] != main["id"] and c.get("section") == main.get("section")
                   and re.search(r"решение об одностороннем отказе", c["text"], re.I)
                   and re.search(r"по основаниям", c["text"], re.I)]
        if len(related) == 1 and main.get("section"):
            body = _body(main)
            return [_part(main, "Нет, " + body[0].lower() + body[1:]), _part(related[0], _body(related[0]))]
    if "суд" in question and re.search(r"до обращени|досудебн|перед обращени", question):
        rules = [c for c in clauses if all(x in c["text"].lower() for x in
                                          ("переговор", "претензи", "обращения в суд"))]
        if len(rules) == 1:
            return [_part(rules[0], _body(rules[0]))]
    return []


def clause_draft(question, indexed, hits, refs):
    """Читаем короткие пункты, найденные для вопроса. В явной ссылке ограничиваемся указанными пунктами."""
    q = " ".join(question.casefold().replace("ё", "е").split())
    scope = [c for c in indexed.values() if not c["id"].startswith("app") and len(c["text"]) <= 1800
             and (not refs or c["id"] in refs or c.get("number") in refs)]
    found = {h["clause_id"] for h in hits}
    clauses = [c for c in scope if c["id"] in found]
    if re.search(r"\bкто\b", q) and "постав" in q and re.search(r"\bкому\b|получател", q):
        return _delivery_parties(clauses)
    if re.search(r"\bпен(?:я|и|ю|ей|ям|ях)\b", q):
        return _penalties(q, clauses)
    if "количеств" in q and "качеств" in q and re.search(r"срок|день|дн[яе]|сегодня|отсчет", q):
        return _inspection(clauses)
    if len(refs) == 1 and "оплат" in q and re.search(r"сколько|срок|отсчет|считать", q):
        return _payment(clauses)
    return _procedure(q, clauses, scope)
