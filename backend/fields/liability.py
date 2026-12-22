"""Явные условия ответственности. При неоднозначной структуре оставляем пункт модели."""
import re
from decimal import Decimal

from ..risk.risk_conditions import DATIVE, GENITIVE, ROLE, SUBJECT, payment_roles
from .field_schemas import Evidence, Sanction


def body(clause):
    # Номер страницы между вводной строкой и списком из PDF.
    raw = re.sub(r":\s*\n\s*\d{1,3}\s*\n\s*(?=[-–—]\s+)", ": ", clause["text"])
    text = " ".join(raw.lower().replace("ё", "е").split())
    return re.sub(r"^\d+(?:\.\d+)*\.? ", "", text)


def responsible_party(word):
    return {"заказчиком": "Заказчик", "поставщиком": "Поставщик",
            "исполнителем": "Исполнитель", "подрядчиком": "Подрядчик"}[word]


def sanction(clauses, party, breach, consequence, rate=None, basis=None, accrual=None, limits=None):
    return Sanction(party=party, breach=breach, consequence=consequence, amount_or_rate=rate,
                    basis=basis, accrual=accrual, limits=limits,
                    sources=[Evidence(clause_id=c["id"], quote=c["text"].strip()) for c in clauses])


# Сторона определяется по тому, кто допустил просрочку, а не по тому, кто начисляет пеню.
_DEBTOR = re.compile(r"за каждый день просрочки исполнения (?:обязательства )?"
                     r"(заказчиком|поставщиком|подрядчиком|исполнителем)\b")
_RATE = re.compile(r"в размере (одной трехсотой|1/\d{1,6}) действующей на (?:дату|день) уплаты пен(?:и|ей) "
                   r"ключевой ставки (?:центрального банка российской федерации|цб рф) от ")
_NEXT = "начиная со дня, следующего после дня истечения установленного контрактом срока исполнения "
_EXCEPTION = "за исключением случаев, если законодательством российской федерации установлен иной порядок начисления пени"


def penalty(c, text):
    text = text.replace("установленного настоящим контрактом", "установленного контрактом")
    text = text.replace("российской федерации цены контракта уменьшенной",
                        "российской федерации от цены контракта, уменьшенной")
    text = re.sub(r"(иной порядок начисления пени\.) \d{1,3}$", r"\1", text)
    security = re.match(r"(?:в случае )?если поставщиком не предоставлено новое обеспечение исполнения контракта", text)
    debtor = _DEBTOR.search(text)
    if not (text.startswith("пеня начисляется") or security):
        return None
    if security and not debtor and "за каждый день просрочки указанного обязательства заказчиком начисляется пеня" in text:
        party = "Поставщик"
    elif debtor:
        party = responsible_party(debtor[1])
    else:
        return None
    rates = list(_RATE.finditer(text))
    no_start = re.fullmatch(r"пеня начисляется за каждый день просрочки исполнения \w+ обязательства, "
                            r"предусмотренного контрактом, в размере .+", text)
    if (len(rates) != 1 or (_NEXT not in text and not no_start) or text.count("ключевой ставки") != 1
            or re.search(r"%|процент|не более|не менее|но не|за исключением(?! случаев, если законодательством)", text)):
        return None
    rate = rates[0]
    fraction = "1/300" if rate[1] == "одной трехсотой" else rate[1]
    if fraction.split("/")[1].startswith("0"):
        return None
    tail = text[rate.end():].rstrip(".")
    limits = None
    if tail.endswith(", " + _EXCEPTION):
        limits = "Кроме случаев, когда законодательством установлен иной порядок начисления пени"
        tail = tail.removesuffix(", " + _EXCEPTION)
    tail = re.sub(", " + _NEXT + r"(?:указанного )?обязательства$", "", tail)
    if re.fullmatch(r"не ?уплаченной в срок суммы", tail):
        basis = "Не уплаченная в срок сумма"
    elif re.fullmatch(r"цены контракта( \(отдельного этапа исполнения контракта\))?, уменьшенной на сумму, "
                      r"пропорциональную объему обязательств, предусмотренных контрактом"
                      r"( \(соответствующим отдельным этапом исполнения контракта\))? и фактически исполненных "
                      r"(?:поставщиком|подрядчиком|исполнителем)", tail):
        basis = "Цена контракта" + (" или этапа" if "этапа" in tail else "")
        basis += " за вычетом суммы, пропорциональной фактически исполненному объёму"
    else:
        return None
    breach = "Просрочка предоставления нового обеспечения" if security else "Просрочка исполнения обязательства"
    if security and "отзыва" in text and "лицензии" in text:
        breach += " при отзыве лицензии банка-гаранта"
    accrual = "За каждый день просрочки"
    if _NEXT in text:
        accrual += " со дня, следующего за истечением срока"
    return sanction([c], party, breach, "Пеня", fraction + " ключевой ставки ЦБ РФ на день уплаты пени",
                    basis, accrual, limits)


def security_penalty(c, text, penalties):
    """Ссылка на раздел допустима только при одной подходящей ставке для этого должника."""
    debtor = _DEBTOR.search(text)
    link = re.search(r"начисляется пеня в размере, определенном .+ (?:статьей|разделе) (\d+) контракта\.?$", text)
    if not (link and debtor and "обеспечени" in text and "предоставить новое" in text
            and not re.search(r"%|ключевой ставки|не более|не менее", text)):
        return None
    party = responsible_party(debtor[1])
    matches = [p for cid, p in penalties.items() if p and p.party == party
               and cid.split(".")[0] == link[1] and p.breach == "Просрочка исполнения обязательства"]
    if len(matches) != 1:
        return None
    base = matches[0]
    return base.model_copy(update={"breach": "Просрочка предоставления нового обеспечения",
                                   "sources": [Evidence(clause_id=c["id"], quote=c["text"].strip()), *base.sources]})


# Проверяем всю шкалу, в том числе порядок границ. Никаких ставок по умолчанию.
_MONEY = r"(\d+(?:[.,]\d+)?) (млн|млрд)\.? рублей"
_TIER = re.compile(
    r"(?P<value>\d+(?: \d{3})*(?:[.,]\d+)?) (?P<unit>рублей|процент(?:а|ов)?)"
    r"(?P<base> (?:начальной \(максимальной\) )?цены контракта(?: \(этапа\))?)?"
    r"(?: в случае)?, если цена контракта(?: \(этапа\))? "
    rf"(?:(не превышает|превышает) {_MONEY}|составляет от {_MONEY} до {_MONEY})(?: \(включительно\))?")
_ENUM = re.compile(r"(?:^|\s)([а-я])\) ")
_CAP = re.compile(r"общая сумма начисленных штрафов за (?:неисполнение или )?ненадлежащее исполнение "
                  r"(\w+) обязательств, предусмотренных (?:настоящим )?контрактом, не может превышать цену контракта\.?")
_FINE = re.compile(r"за каждый факт неисполнения (?:или ненадлежащего исполнения )?"
                   r"(заказчиком|поставщиком|подрядчиком|исполнителем) обязательств")
_BOUNDED = re.compile(r"в размере (\d+(?:[.,]\d+)?)(?: процент(?:а|ов)?|%) цены контракта( \(этапа\))?"
                      r", но не более (\d+(?: \d{3})*) (тыс\.? )?рублей и не менее "
                      r"(\d+(?: \d{3})*) (тыс\.? )?рублей\.?$")


def scale(parts, *, upper_required=True):
    """Форматируем подтверждённые диапазоны без подстановки отсутствующих ступеней."""
    result = []
    last = Decimal(0)
    base = None
    for index, part in enumerate(parts):
        match = _TIER.fullmatch(part.strip(" ;."))
        if not match:
            return None
        value, unit, kind, condition, bound, size, low, lo_unit, high, hi_unit = match.groups()
        if (unit == "рублей") != (kind is None) or (index and base != kind):
            return None
        base = kind
        amount = value + (" руб." if unit == "рублей" else "%")
        def threshold(number, magnitude):
            return Decimal(number.replace(",", ".")) * (1000 if magnitude == "млрд" else 1)
        if condition == "не превышает" and not index:
            last = threshold(bound, size)
            label = f"До {bound} {size} руб."
        elif condition == "превышает" and index == len(parts)-1 and threshold(bound, size) == last:
            label = f"свыше {bound} {size}"
        elif low and index and threshold(low, lo_unit) == last and threshold(high, hi_unit) > last:
            last = threshold(high, hi_unit)
            label = f"от {low}" + (f" {lo_unit}" if lo_unit != hi_unit else "") + f" до {high} {hi_unit}"
        else:
            return None
        result.append(f"{label} — {amount}")
    if len(result) < 2 or (upper_required and not result[-1].startswith("свыше")):
        return None
    return ", ".join(result), base


def fine(c, text, caps, children=()):
    head = _FINE.match(text)
    if not head or "штраф" not in text:
        return None
    party = responsible_party(head[1])
    matching = caps.get((c["id"].split(".")[0], head[1]), [])
    if len(matching) > 1:
        return None
    limits = "Общая сумма штрафов стороны не выше цены контракта" if matching else None
    bounded = _BOUNDED.search(text)
    if bounded and "за исключением просрочки" in text and "штрафа" in text:
        percent, stage, upper, top_unit, lower, low_unit = bounded.groups()
        high = int(upper.replace(" ", "")) * (1000 if top_unit else 1)
        low = int(lower.replace(" ", "")) * (1000 if low_unit else 1)
        if low > high:
            return None
        basis = "Цена контракта или этапа" if stage else "Цена контракта"
        bounds = f"от {low:,} до {high:,} руб.".replace(",", " ")
        rate = f"{percent}% от {basis.lower().replace('цена', 'цены')}, {bounds}"
        breach = text[len("за каждый факт "):bounded.start()].split(", размер штрафа")[0]
        return sanction([c, *matching], party, breach, "Штраф", rate, basis, "За каждый факт", limits)
    if children and "наиболее высокую цену за право заключения" in text and text.endswith(":"):
        if len(children) != 2 or not all(body(v).startswith("в случае") for v in children):
            return None
        text += " а) " + body(children[0]) + " б) " + body(children[1])
    text = text.replace("в случае если цена контракта", "в случае, если цена контракта")
    text = re.sub(r"([:;]) [-–—] (?=\d)", r"\1 ", text) if children else text
    pieces = _ENUM.split(text)
    if len(pieces) == 1:
        intro, *parts = re.split(r" [-–—] (?=\d)", text)
    else:
        if "".join(pieces[1::2]) != "абвгдежзийклмнопрстуфхцчшщэюя"[:len(pieces)//2]:
            return None
        intro, parts = pieces[0], pieces[2::2]
    if ("наиболее высокую цену за право заключения" in intro and "за исключением просрочки" in intro
            and len(parts) == 2):
        variants = []
        for i, part in enumerate(parts):
            condition = "не превышает" if i == 0 else "превышает"
            prefix = f"в случае, если цена контракта {condition} начальную (максимальную) цену контракта: "
            if not part.startswith(prefix):
                return None
            parsed = scale(part[len(prefix):].rstrip("; ").split("; "), upper_required=False)
            if not parsed or parsed[1] != (" начальной (максимальной) цены контракта" if not i else " цены контракта"):
                return None
            variants.append(parsed[0])
        if variants[0] != variants[1]:
            return None
        return sanction([c, *children], party, "Неисполнение победителем, предложившим наивысшую цену за право заключения контракта, кроме просрочки",
                        "Штраф", variants[0], "НМЦК, если цена контракта не превышает НМЦК, иначе цена контракта",
                        "За каждый факт")
    if "стоимостного выражения" in intro and re.search(r"не име(?:ет|ют) стоимостного выражения", intro):
        breach = "Нарушение обязательства без стоимостного выражения"
    elif "за исключением просрочки" in intro and "победител" not in intro:
        breach = "Неисполнение" + (" или ненадлежащее исполнение" if "ненадлежащего" in intro else " обязательства") + ", кроме просрочки"
    else:
        return None
    parsed = scale(parts)
    if not parsed or (parsed[1] and "максимальной" in parsed[1]):
        return None
    basis = "Цена контракта или этапа" if "этапа" in (parsed[1] or "") else "Цена контракта"
    return sanction([c, *matching], party, breach, "Штраф", parsed[0], basis, "За каждый факт", limits)


def exception(c, text, context):
    if re.fullmatch(r"(?:сторона освобождается|стороны (?:настоящего контракта )?освобождаются) "
                    r"от уплаты неустойки(?: \(штрафа, пен(?:и|ей)\))?, если докаж(?:ет|ут), что "
                    r"неисполнение или ненадлежащее исполнение обязательства(?:, предусмотренного контрактом,)? "
                    r"произошло вследствие (?:обстоятельств )?непреодолимой силы или по вине другой стороны\.", text):
        return sanction([c], "Стороны", "Непреодолимая сила или вина другой стороны",
                        "Освобождение от неустойки при подтверждении основания")
    docs = re.fullmatch(r"в случае нарушения поставщиком срока представления документов, предусмотренного пунктом "
                        r"(\d+(?:\.\d+)+) контракта, заказчик не несет ответственность, установленную пунктами "
                        r"(\d+(?:\.\d+)+)\s*[-–—]\s*(\d+(?:\.\d+)+) контракта\.", text)
    if docs and docs[1] in context:
        return sanction([c, context[docs[1]]], "Заказчик",
                        f"Нарушение поставщиком срока представления документов по п. {docs[1]}",
                        "Освобождение заказчика от санкций", limits=f"В пределах пп. {docs[2]}–{docs[3]}")


def damages(c, text):
    mutual = re.fullmatch(
        r"(?:в случае [^.;]+ одной из сторон (?:эта сторона|сторона, нарушившая обязательство,)|"
        r"любая из сторон (?:договора|контракта), не исполнившая [^.;]+,) обязана возместить другой стороне "
        r"причиненные (?:таким неисполнением )?убытки(?: (в части, не покрытой неустойкой|\(реальный ущерб\)))?\.?", text)
    if mutual:
        breach = re.split(r" (?:эта сторона|сторона, нарушившая|обязана возместить)", text)[0].rstrip(",")
        return sanction([c], "Стороны", breach, "Возмещение убытков",
                        mutual[1].strip("()").capitalize() if mutual[1] else None)
    subcontract = re.fullmatch(r"в случае привлечения к исполнению (?:контракта|договора) соисполнителей, "
                               rf"ответственность перед заказчиком за неисполнение обязательств по (?:контракту|договору) несет ({SUBJECT})\.?", text)
    if subcontract:
        return sanction([c], ROLE[subcontract[1]], "Неисполнение обязательств соисполнителями",
                        "Ответственность перед заказчиком")
    packing = re.search(r"\b(поставщик|исполнитель) несет ответственность за (?:всякого рода )?"
                        r"порчу товара вследствие (?:некачественной или )?ненадлежащей упаковки\.$", text)
    if packing and text.count("ответственност") == 1 and not re.search(r"штраф|убытк|неустойк", text):
        return sanction([c], packing[1].capitalize(), "Повреждение товара из-за ненадлежащей упаковки",
                        "Ответственность за повреждения")
    harm = re.fullmatch(r"в случае причинения имущественного вреда заказчику по вине (поставщика|подрядчика), "
                        r"последний несет материальную ответственность в размере реального ущерба\. "
                        r"факт ущерба и виновная сторона устанавливаются комиссией, состоящей из полномочных "
                        r"представителей заинтересованных сторон\.", text)
    if harm:
        party = harm[1][:-1].capitalize()
        return sanction([c], party, f"Имущественный вред заказчику по вине {harm[1]}", "Возмещение убытков",
                        "Реальный ущерб", "Факт ущерба и вину устанавливает комиссия сторон")
    rights = re.fullmatch(r"все убытки, понесенные заказчиком в случае нарушения исключительных прав третьих лиц "
                          r"на результаты интеллектуальной деятельности при поставке и использовании товара, "
                          r"в том числе вследствие [^.]+, включая судебные расходы и возмещение материального ущерба, "
                          r"возмещаются (поставщиком|подрядчиком|исполнителем) в полном объеме\.", text)
    if rights:
        return sanction([c], responsible_party(rights[1]), "Нарушение исключительных прав третьих лиц",
                        "Возмещение убытков, включая судебные расходы и материальный ущерб", "В полном объёме")


_PAYMENT = re.compile(
    rf"в случае (?P<breach>.+?)\s+(?:(?P<payer>{SUBJECT}) (?:обязан |должен )?"
    rf"(?:уплачивает|оплатить|уплатить|выплачивает) (?:по требованию {GENITIVE} |{DATIVE} )?"
    rf"|{SUBJECT} (?:вправе|имеет право) (?:взыскать|требовать) с (?P<debtor>{GENITIVE}) )"
    r"(?P<kind>пеню|неустойку|штраф) в размере "
    r"(?P<rate>\d+(?:[.,]\d+)?%|(?:1/[1-9]\d*|одной трехсотой) действующей на (?:дату|день) уплаты "
    r"(?:неустойки|пени) ключевой ставки (?:цб рф|центрального банка российской федерации)) от "
    r"(?P<base>[^.;]+?) (?P<period>за каждый (?:(?:календарный |рабочий )?день просрочки|факт)[^.;]*)"
    r"\.?(?: (?P<claim>требование об оплате (?:неустойки|штрафа) [^.]+|требование об уплате пени [^.]+)\.?)?")


def direct_payment(c, text):
    """Платёж, его основание и условие предъявления требования в одном пункте."""
    payment = _PAYMENT.fullmatch(text)
    if payment and text.count("в размере") == 1 and not re.search(
            r"штраф|неустойк|пен[яию]\b|за исключением", payment["breach"]):
        rate = payment["rate"]
        if "/" in rate or rate.startswith("одной"):
            rate = rate.replace("одной трехсотой", "1/300")
            rate = re.sub(r" действующей на (?:дату|день) уплаты (\w+) ключевой ставки .+$",
                          r" ключевой ставки ЦБ РФ на день уплаты \1", rate)
        name = {"пеню": "Пеня", "штраф": "Штраф", "неустойку": "Неустойка"}[payment["kind"]]
        return sanction([c], ROLE[payment["payer"] or payment["debtor"]], payment["breach"].rstrip(","),
                        name, rate, payment["base"], payment["period"], payment["claim"])
    fine = re.fullmatch(r"за ([^.;]+?), (?:в срок ([^.;]+?), )?\w+ вправе предъявить \w+ требование "
                        r"об уплате штрафа в размере [\d ]+(?: \([^)]+\))? рублей(?: 00 копеек)?\.?", text)
    if fine:
        payments = list(payment_roles(text))
        if len(payments) == 1 and payments[0][2]:
            payer, _, amount = payments[0]
            return sanction([c], payer, fine[1], "Штраф", amount + " руб.", limits=fine[2])


def setoff(c):
    """Сохраняем условие вычета дословно. Нарушение поставки и неоплата санкций различаются."""
    text = re.sub(r"^\d+(?:\.\d+)*\.? ", "", " ".join(c["text"].split()))
    match = re.fullmatch(
        r"(?P<condition>(?:если на день оплаты|в случае (?:неисполнения|ненадлежащего исполнения)) [^.]+?)"
        r",? заказчик (?P<verb>производит|вправе произвести|вправе производить) оплату [^.]+?"
        r"(?:за вычетом|с уч[её]том вычета) (?P<amount>[^.]+(?:неусто[йе]\w*|штраф\w*)[^.]*)\.", text, re.I)
    if not match:
        return None
    names = re.findall(r"\b(поставщик|подрядчик|исполнитель|исполнител)(?:ом|ем)?\b", match["condition"], re.I)
    if len(names) != 1:
        return None
    party = names[0].capitalize()
    if party == "Исполнител":
        party = "Исполнитель"
    action = "Удержание из оплаты по контракту"
    if match["verb"].lower().startswith("вправе"):
        action = "Право заказчика на удержание из оплаты"
    return sanction([c], party, match["condition"], action, basis=match["amount"])


def explicit_sanctions(context):
    texts = {cid: body(c) for cid, c in context.items()}
    caps = {}
    for cid, text in texts.items():
        # Убираем лишь оформленную ссылку на пункт правил, а в цитате сохраняем оригинал.
        limit = _CAP.fullmatch(re.sub(r' \(<a href="[^"]+">пункт \d+</a> правил\)\.?$', "", text))
        if limit:
            caps.setdefault((cid.split(".")[0], limit[1]), []).append(context[cid])
    penalties = {cid: penalty(context[cid], text) for cid, text in texts.items()
                 if not cid.startswith("app") and len(text) <= 8000}
    for cid, standard in penalties.items():
        c, text = context[cid], texts[cid]
        children = [v for k, v in context.items() if k.startswith(cid + ".")] if text.endswith(":") else []
        record = (standard or security_penalty(c, text, penalties)
                  or fine(c, text, caps, children) or exception(c, text, context)
                  or damages(c, text) or direct_payment(c, text) or setoff(c))
        if record:
            yield cid, record
