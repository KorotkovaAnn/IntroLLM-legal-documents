"""Проверки формулировок в цитатах договора. Вывод о риске остаётся за агентом."""
import re


RENEWAL_TERMS = re.compile(
    r"пролонг|автоматическ|продл[еёия]|продлев|возобнов|на\s+(?:новый|следующий|очередной|тот же)\s+(?:срок|год|период)"
    r"|если\s+ни\s+одна\s+из\s+сторон|при\s+отсутствии\s+возражени|считается\s+заключ[её]нным\s+на"
    r"|(?:неполучени|отсутстви)\w*\s+(?:письменного\s+)?уведомлен", re.I)
TERM_CHANGE = re.compile(
    r"пролонг|продл[еия]|возобнов|считается (?:вновь )?заключенным|действу\w* (?:далее|еще|на следующий)"
    r"|вступает в силу на новый|продолжает действовать")
OTHER_TERM = re.compile(
    r"гарантийн\w* срок|гарантия\b|срок\w* гарантии|срок\w* (?:исполнения|выполнения|поставки|приемки|устранения)"
    r"|срок\w* (?:действия )?(?:обеспечения|банковской гарантии)|продл\w* гаранти")
BY_AGREEMENT = re.compile(
    r"не (?:подлежит |будет |считается |может быть )?(?:автоматическ\w* )?(?:продл|возобнов|пролонг)"
    r"|(?:продлени\w*|пролонгаци\w*) не (?:допускается|предусмотрен|подлежит)"
    r"|(?:может быть|вправе) (?:продл|пролонг|возобнов)"
    r"|по (?:взаимному |письменному |дополнительному )*(?:соглашению|согласию)"
    r"|с (?:письменного )?согласия (?:обеих )?сторон"
    r"|(?:путем|при условии|после) (?:заключения|подписания|оформления) (?:дополнительного )?соглашения")
SANCTION = re.compile(r"\b(?:пен[яию]|пеней|штраф\w*|неусто[йе]\w*)\b", re.I)


def sentences(text):
    return re.split(r"(?<=[.!?])\s+(?!\d)", " ".join(text.lower().replace("ё", "е").split()))


# Ищем явные утверждения в выводе модели, без классификации самих условий договора.
RISK_PRESENT = re.compile(
    r"(?<!не )(?<!не был )(?<!не было )\b(?:выявлено неблагоприятное условие|неблагоприятное условие выявлено"
    r"|(?:выявлен|обнаружен) риск|риск (?:выявлен|обнаружен)"
    r"|созда(?:ет|ют) (?:дополнительный )?риск для)\b")
RISK_ABSENT = re.compile(
    r"\b(?:в изученных условиях признаки не выявлены|признаки риска не выявлены"
    r"|не (?:было )?выявлено (?:признаков риска|неблагоприятных условий|неблагоприятное условие)"
    r"|(?:риск|неблагоприятное условие) (?:отсутствует|не (?:было? )?(?:выявлен|обнаружен)о?)"
    r"|не созда(?:ет|ют) (?:дополнительного |дополнительный )?риска?)\b")
UNDECIDED = re.compile(
    r"\b(?:не хватает существенных сведений|источники противоречат друг другу"
    r"|(?:недостаточно данных|данных недостаточно) для (?:оценки риска|вывода))\b")


def finding_mismatch(status, impact, explanation):
    """Запрашиваем повторную оценку, но никогда не выводим статус из текста."""
    for field, text in (("описании последствий", impact), ("пояснении", explanation)):
        for sentence in sentences(text):
            if status != "risk_found" and RISK_PRESENT.search(sentence):
                return f"В {field} прямо указан риск, хотя итоговый статус этого не подтверждает."
            if status != "not_found" and RISK_ABSENT.search(sentence):
                return f"В {field} прямо указано отсутствие риска, хотя итоговый статус другой."
            if status != "insufficient" and UNDECIDED.search(sentence):
                return f"В {field} указана невозможность оценки, хотя выбран однозначный статус."


def renewal_basis(quote):
    """Есть ли в цитате возможное начало нового периода без нового соглашения?"""
    for sentence in sentences(quote):
        if not TERM_CHANGE.search(sentence) or BY_AGREEMENT.search(sentence):
            continue
        if OTHER_TERM.search(sentence) and not re.search(
                r"(?:договор|контракт) (?:считается |автоматически )*(?:продл|пролонг|возобнов)", sentence):
            continue
        if re.search(r"автоматическ|(?:новый|очередной|следующий|тот же) (?:календарный )?(?:срок|период|год)"
                     r"|при отсутствии|в случае (?:отсутствия|неполучения)|если .{0,180}не |ни одна из сторон"
                     r"|без (?:подписания|заключения|дополнительного соглашения)"
                     r"|считается (?:продл|возобнов)|каждый год|ежегодно", sentence):
            return True
    return False


# Учитываем падежи обеих сторон. Одинокое упоминание роли не определяет плательщика.
PARTIES = (
    ("заказчик", "заказчика", "заказчику", "заказчиком"),
    ("покупатель", "покупателя", "покупателю", "покупателем"),
    ("поставщик", "поставщика", "поставщику", "поставщиком"),
    ("подрядчик", "подрядчика", "подрядчику", "подрядчиком"),
    ("исполнитель", "исполнителя", "исполнителю", "исполнителем"),
)
ROLE = {form: party[0].capitalize() for party in PARTIES for form in party}
SUBJECT, GENITIVE, DATIVE, INSTRUMENTAL = ("(?:" + "|".join(forms) + ")" for forms in zip(*PARTIES))
PAYMENTS = [
    re.compile(rf"\b(?P<recipient>{SUBJECT}) (?:вправе |может )?(?:предъявить|направить|предъявляет|направляет) "
               rf"(?P<payer>{DATIVE}) требовани\w* (?:об уплате|о взыскании)"),
    re.compile(rf"\b(?P<recipient>{SUBJECT}) (?:вправе |может )?(?:взыскать с|потребовать от|требует от) "
               rf"(?P<payer>{GENITIVE})\b"),
    re.compile(rf"\b(?P<payer>{SUBJECT}) (?:обязан |должен )?(?:уплачивает|выплачивает|платит|оплачивает|"
               rf"уплатить|выплатить|оплатить) (?P<recipient>{DATIVE})\b"),
    re.compile(rf"\b(?:уплачивается|уплачиваются|выплачивается|выплачиваются) "
               rf"(?P<payer>{INSTRUMENTAL}) (?P<recipient>{DATIVE})\b"),
]
RUBLES = re.compile(r"(?<![\d.,])(\d+(?: \d{3})*)(?:[,.]00)?(?: \([^)]{1,100}\))? *(?:руб|₽)")
PAYS = re.compile(rf"\b({SUBJECT}) (?:также |может быть |будет )*(?:обязан |должен )?"
                  r"(?:упла[тч]|опла[тч]|выпла[тч]|платит|заплатит)")


def amount(sentence):
    values = RUBLES.findall(sentence)
    if len(values) == 1 and not re.search(r"если цена|млн\.|млрд\.|в зависимости от цены", sentence):
        return values[0].replace(" ", "")


def payment_roles(quote):
    """Извлекаем только явное направление взыскания из одного предложения."""
    for sentence in sentences(quote):
        if not SANCTION.search(sentence):
            continue
        for pattern in PAYMENTS:
            match = pattern.search(sentence)
            if not match:
                continue
            payer, recipient = ROLE[match["payer"]], ROLE[match["recipient"]]
            if payer != recipient:
                yield payer, recipient, amount(sentence)
            break


def reversed_payment(sources, statements):
    """Проверяем только однозначную сумму штрафа с явно названными сторонами."""
    directions = {}
    for source in sources:
        for payer, recipient, rubles in payment_roles(source["quote"]):
            if rubles:
                directions.setdefault(rubles, set()).add((payer, recipient))
    for text in statements:
        for sentence in sentences(text):
            roles = directions.get(amount(sentence), set())
            if len(roles) != 1 or not SANCTION.search(sentence):
                continue
            payer, recipient = next(iter(roles))
            if (claim := PAYS.search(sentence)) and ROLE[claim[1]] == recipient:
                return f"Перепутаны стороны платежа. Плательщик — {payer}, получатель — {recipient}."
