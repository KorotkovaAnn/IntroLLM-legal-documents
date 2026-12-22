"""Разбор таблиц поставки. Координаты относятся к неизменённому тексту договора."""
from datetime import datetime
import re

from . import field_schemas as schema


_STAGE = re.compile(r"(?<!\w)(?:(\d{1,4})\s*(?:-?й\s+)?этап\b|этап\s*№?\s*(\d{1,4})\b)", re.I)
_DATE = re.compile(r"\d{2}\.\d{2}\.\d{4}")
_COLUMNS = re.compile(
    r"началопоставки(?:товара)?окончаниепоставки(?:товара)?"
    r"окончание(?:поставки(?:товара)?|этапа)\(включая(?:срок)?поставки,"
    r"(?:срок)?приемкии(?:срок)?оплаты\)")


def delivery_windows(clause, table_offsets):
    """Только однозначный график с тремя датами на этап. Иначе вся таблица идёт в LLM."""
    text, base = clause["text"], clause["start"]
    stages = list(_STAGE.finditer(text))
    if not stages or not re.search(r"\bпоставщик\w*\b", text, re.I):
        return []
    date_rows = {tuple(row) for row in table_offsets if len(row) == 4}
    records = []
    for index, stage in enumerate(stages, 1):
        if int(stage[1] or stage[2]) != index:
            return []
        limit = stages[index].start() if index < len(stages) else len(text)
        dates = list(_DATE.finditer(text, stage.end(), limit))
        if len(dates) != 3:
            return []
        header = re.sub(r"[\s|]+", "", text[stage.end():dates[0].start()]).casefold().replace("ё", "е")
        if not _COLUMNS.search(header):
            return []
        try:
            values = [datetime.strptime(m[0], "%d.%m.%Y") for m in dates]
        except ValueError:
            return []
        if not values[0] <= values[1] <= values[2]:
            return []
        a, b, c = dates
        if any(text[x.end():y.start()].strip(" \n\t\r|\xa0") for x, y in ((a, b), (b, c))):
            return []
        # При склейке цифр проверяем каждую границу по исходным ячейкам DOC.
        if text[a.start()-1].isdigit() or any(text[m.end():m.end()+1].isdigit() for m in dates):
            offsets = (base + a.start(), base + b.start(), base + c.start(), base + c.end())
            if offsets not in date_rows:
                return []
        quote = text[stage.start():c.end()]
        source = dict(quote=quote, clause_id=clause["id"], start=base + stage.start(), end=base + c.end())
        records.append(dict(stage=index, start=a[0], end=b[0], completion=c[0], source=source))
    return records


def staged_deliveries(clause, table_offsets):
    records = []
    for window in delivery_windows(clause, table_offsets):
        index, source = window["stage"], window["source"]
        for action, party, term in (
            (f"Поставка по этапу {index}", "Поставщик", f'С {window["start"]} по {window["end"]}'),
            (f"Завершение этапа {index} с приёмкой и оплатой", "Стороны", f'По {window["completion"]}'),
        ):
            record = schema.Deadline(category="Исполнение", action=action, party=party, term=term,
                                     trigger=None, day_type=None,
                                     sources=[schema.Evidence(clause_id=clause["id"], quote=source["quote"])])
            records.append((record, source))
    return records


_BATCH = re.compile(
    r"поставка\s+товара\s+осуществляется\s+партиями\s+"
    r"(?P<period>[сc]\s+даты\s+заключения\s+(?:контракта|договора)\s+по\s+\d\d\.\d\d\.\d{4})(?!\d)"
    r"(?:\s+года)?\s+по\s+заявкам\s+Заказчика\s+"
    r"(?P<term>в\s+течение\s+[1-9]\d*(?:-ти)?\s+(?P<days>рабочих|календарных|банковских)\s+дней)\s+"
    r"с\s+момента\s+подачи\s+(?P<pre>предварительной\s+)?заявки(?:\s+Заказчика)?"
    r"(?:\s*\([^()]*\))?\.", re.I)
_HOURS = re.compile(
    r"(?:передача|поставка)\s+партии\s+товара\s+Заказчику\s+производится\s+"
    r"(?P<term>в\s+рабочий\s+день\s+в\s+рабочее\s+время\s+с\s+"
    r"(?:[01]?\d|2[0-3])[.:][0-5]\d(?:\s+часов)?\s+до\s+"
    r"(?:[01]?\d|2[0-3])[.:][0-5]\d(?:\s+часов)?\s+по\s+московскому\s+времени)\.", re.I)


def batch_deliveries(context):
    """Связываем ссылку в основном договоре с единственным календарным планом."""
    apps = [c for cid, c in context.items() if cid.startswith("app")]
    if len(apps) != 1:
        return []
    app = apps[0]
    text = app["text"]
    title = re.search(r"приложение\s*№\s*(\d+)\b", text[:200], re.I)
    batches = list(_BATCH.finditer(text))
    if not title or len(batches) != 1 or len(_DATE.findall(text)) != 1 or not re.search(r"\bпоставщик\b", text, re.I):
        return []
    batch = batches[0]
    try:
        datetime.strptime(batch["period"][-10:], "%d.%m.%Y")
    except ValueError:
        return []
    links = [c for cid, c in context.items() if not cid.startswith("app")
             and re.search(r"поставк.*партиями.*календарн\w*\s+план\w*.*приложение\s*№\s*"
                           + title[1] + r"\b", c["text"], re.I | re.S)]
    if len(links) != 1:
        return []
    main = links[0]
    hours = [(c["id"], m) for c in context.values() for m in _HOURS.finditer(c["text"])]
    for c in context.values():
        if c is not main and c is not app and not _HOURS.fullmatch(re.sub(r"^\s*[\d.]+\s+", "", c["text"]).strip()):
            return []
    remaining = _HOURS.sub("", _BATCH.sub("", text))
    if len({m["term"].lower() for _, m in hours}) > 1 or re.search(
            r"в течение|не позднее|\d+[:.]\d{2}\b|\d+\s+(?:рабоч|календарн)", remaining, re.I):
        return []
    if hours:
        window = re.findall(r"\d{1,2}[.:]\d{2}", hours[0][1]["term"])
        clocks = re.findall(r"(?<![\d.])\d{1,2}[.:]\d{2}(?![\d.])", main["text"])
        if clocks and clocks != window:
            return []
    link = schema.Evidence(clause_id=main["id"], quote=main["text"].strip())
    source = schema.Evidence(clause_id=app["id"], quote=batch[0])
    trigger = "Подача " + ("предварительной " if batch["pre"] else "") + "заявки заказчика"
    signed = re.compile(r"не\s*подписанной\s+Заказчиком\s+заявки\s+не\s+допускается", re.I).search(text, batch.end())
    if signed:
        trigger += " с подписью заказчика"
        source = schema.Evidence(clause_id=app["id"], quote=text[batch.start():signed.end()])

    def delivery(action, term, sources, trigger=None):
        return schema.Deadline(category="Исполнение", action=action, party="Поставщик",
                               term=term, trigger=trigger, day_type=None, sources=sources)
    result = [
        delivery("Поставка партиями", batch["period"], [link, source]),
        delivery("Поставка одной партии", batch["term"], [source], trigger),
    ]
    if hours:
        evidence = [schema.Evidence(clause_id=cid, quote=m[0]) for cid, m in hours]
        result.append(delivery("Время поставки", hours[0][1]["term"], evidence))
    return result


# Варианты, где прямо указаны и плательщик, и событие отсчёта.
_PAYMENT = re.compile(
    r"(?:срок оплаты по (?P<stage>каждому этапу)\s*[-–—:]?|"
    r"оплата по контракту осуществляется по факту поставки партии товара"
    r"(?:, предусмотренного спецификацией \([^()]+\))?) "
    r"(?P<term>в течение [1-9]\d* (?:рабочих|календарных|банковских) дней) "
    r"с даты подписания Заказчиком документа о при[её]мке"
    r"(?:, предусмотренного пунктом \d+(?:\.\d+)+\.? контракта)?\.", re.I)
_DEBIT = re.compile(
    r"(?:оплата по контракту осуществляется в безналичном порядке путем перечисления денежных средств "
    r"со счета Заказчика на счет Поставщика\. )?"
    r"датой оплаты считается (?P<term>дата списания денежных средств со сч[её]та Заказчика)\.", re.I)


def settlements(context):
    """Если осталось хотя бы одно неразобранное условие платежа, используем LLM."""
    result = []
    for cid, c in context.items():
        text = re.sub(r"^[\d.]+ ", "", " ".join(c["text"].split()))
        source = schema.Evidence(clause_id=cid, quote=c["text"].strip())
        due = _PAYMENT.match(text)
        if due:
            action = "Оплата каждого этапа" if due["stage"] else "Оплата партии"
            result.append(schema.Deadline(category="Оплата", action=action, party="Заказчик",
                                         term=due["term"], trigger="Подписание заказчиком документа о приёмке",
                                         day_type=None, sources=[source]))
            text = text[due.end():].strip()
        if text:
            paid = _DEBIT.fullmatch(text)
            if not paid:
                return []
            result.append(schema.Deadline(category="Оплата", action="Дата оплаты", party="Заказчик",
                                         term=paid["term"], trigger=None, day_type=None, sources=[source]))
    return result


_VALIDITY = re.compile(
    r"(?:настоящий )?(?:контракт|договор) вступает в силу (?P<start>с даты заключения)"
    r" и действует (?P<end>по \d{2}\.\d{2}\.\d{4})\.", re.I)
_SURVIVAL = re.compile(
    r"окончание срока действия (?:контракта|договора) не освобождает стороны от "
    r"(?:выполнения|исполнения) обязательств по (?:контракту|договору) и ответственности за его нарушени[яе]\.", re.I)
_CHECK = re.compile(
    r"в срок,? (?P<term>не позднее (?:[1-9]\d*(?: \([а-яё ]+\))?|[а-яё]+) "
    r"(?:рабочих|календарных|банковских) дней), следующих за дн[её]м поступления документа о при[её]мке", re.I)
_EIS = r"единой информационной системе(?: в сфере закупок)?"
_CLOCK = re.compile(
    r"(?:сроки поставки товара: поставка товара осуществляется партиями в течение \d{4} года "
    r"в соответствии с графиком поставки \(приложение №\s*\d+ к контракту\)\. )?"
    r"поставка товара осуществляется (?P<term>в рабочие дни с (?:[01]?\d|2[0-3])[.:][0-5]\d "
    r"до (?:[01]?\d|2[0-3])[.:][0-5]\d по московскому времени)\.", re.I)

_MONTHS = "января февраля марта апреля мая июня июля августа сентября октября ноября декабря".split()
_CALENDAR_DATE = rf"(?:\d{{2}}\.\d{{2}}\.\d{{4}}|\d{{1,2}} (?:{'|'.join(_MONTHS)}) \d{{4}})(?: года)?"
_SIGNED = re.compile(
    r"(?:настоящий )?(?:договор|контракт) (?:заключается в порядке, предусмотренном [^.;]+, )?"
    r"вступает в силу (?P<start>с (?:даты|момента) (?:его )?подписания(?: (?:обеими )?сторонами)?)"
    r" и действует (?:(?P<survival>до полного исполнения сторонами (?:своих )?обязательств"
    r"(?: по (?:контракту|договору))?)\. срок действия (?:контракта|договора) установлен )?"
    rf"(?P<period>(?:с (?P<first>{_CALENDAR_DATE}) )?(?P<end>(?:по|до) (?P<last>{_CALENDAR_DATE})"
    r"(?: \(?включительно\)?)?))"
    r"(?:, а (?P<remaining>в части (?:расч[её]тов|оплаты) [-–—] до полного исполнения [^.;]+)"
    r"| и включает в себя выполнение [^.;]+)?\.?", re.I)
_WORK_DAYS = r"\d+(?: \([а-яё ]+\))? рабочих дней"
_DAYS = r"[1-9]\d*(?: \([а-яё ]+\))? (?:(?:календарный|рабочий) день|(?:календарных|рабочих) (?:дня|дней))"
_SERVICE_PERIOD = re.compile(
    r"начало оказания услуг\s*[-–—:]\s*(?P<term>с даты подписания (?:договора|контракта)\. "
    rf"окончание оказания услуг\s*[-–—:]\s*(?P<last>{_CALENDAR_DATE}))\.?", re.I)
_SERVICE_REMEDY = re.compile(
    r"устранение недостатков оказанных услуг производится исполнителем (?:за его сч[её]т и его силами )?"
    r"в срок (?P<term>не более \d+(?:-х)? (?:рабочих|календарных) дней) со дня направления ему акта "
    r"выявленных несоответствий по адресу электронной почты(?:, указанному в договоре)?\.?", re.I)


def _calendar_value(text):
    value = text.lower().removesuffix(" года")
    if " " in value:
        day, month, year = value.split()
        return datetime(int(year), _MONTHS.index(month) + 1, int(day))
    return datetime.strptime(value, "%d.%m.%Y")


def _signed_events(dates, item):
    try:
        last = _calendar_value(dates["last"])
        if dates["first"] and _calendar_value(dates["first"]) > last:
            return []
    except ValueError:
        return []
    if dates["survival"] and dates["remaining"]:
        return []
    events = [("Вступление в силу", dates["start"]), ("Окончание срока действия", dates["end"])]
    if dates["first"]:
        events.append(("Период действия", dates["period"]))
    result = [item(action, term, "Стороны", category="Действие договора") for action, term in events]
    remaining = dates["remaining"] or dates["survival"]
    if remaining:
        result.append(item("Сохранение обязательств", remaining, "Стороны",
                           "Истечение срока действия", "Действие договора"))
    return result


def _performer(context, pattern, parent=None):
    """Роль исполнителя должна явно следовать из одного из доступных пунктов."""
    roles = {}
    for cid, other in context.items():
        if cid.startswith("app") or (parent is not None and (not parent or cid.rpartition(".")[0] != parent)):
            continue
        role = re.match(r"(?:[\d.]+ )?" + pattern, " ".join(other["text"].split()), re.I)
        if role:
            roles[role[1].capitalize()] = schema.Evidence(clause_id=cid, quote=role[0])
    return next(iter(roles.items())) if len(roles) == 1 else None


def _service_terms(text, clause, context):
    """Период услуг и срок исправления в одном разделе. Роль сверяем с предметом договора."""
    period = _SERVICE_PERIOD.search(text)
    remedy = _SERVICE_REMEDY.search(text)
    if not period or not remedy or period.end() > remedy.start():
        return []
    # Не исключаем из запросов раздел с другими сроками.
    rest = " ".join((text[:period.start()], text[period.end():remedy.start()], text[remedy.end():]))
    if re.search(r"\d|в течение|не позднее|не более|(?:со? |после )(?:даты|дня|момента)|"
                 r"\b(?:день|дней|дня|час\w*|месяц\w*|недел\w*|суток)\b", rest, re.I):
        return []
    try:
        _calendar_value(period["last"])
    except ValueError:
        return []
    performer = _performer(context, r"(исполнитель|поставщик|подрядчик) (?:по настоящему \w+ )?"
                           r"(?:принимает на себя обязательства по оказанию услуг|обязуется оказать услуги)\b")
    if not performer:
        return []
    party, evidence = performer
    return [
        schema.Deadline(category="Исполнение", action="Оказание услуг", party=party,
                        term=period["term"], day_type=None, trigger=None,
                        sources=[schema.Evidence(clause_id=clause["id"], quote=period[0]), evidence]),
        schema.Deadline(category="Приёмка", action="Устранить недостатки", party="Исполнитель",
                        term=remedy["term"], day_type=None, trigger="Направление акта исполнителю по электронной почте",
                        sources=[schema.Evidence(clause_id=clause["id"], quote=remedy[0])]),
    ]


def service_events(clause, known_periods=()):
    """Разбираем одно окно приложения. Если хотя бы один срок неоднозначен, оставляем всё окно модели."""
    events = []
    for line in clause["text"].splitlines():
        text = " ".join(line.split())
        if not text:
            continue
        source = schema.Evidence(clause_id=clause["id"], quote=line.strip())

        def append(action, term, trigger):
            events.append(schema.Deadline(category="Исполнение", action=action, party="Исполнитель",
                                          term=term, trigger=trigger, day_type=None, sources=[source]))

        # Повтор того же периода в приложении даст дополнительную цитату после merge_facts.
        period = _SERVICE_PERIOD.fullmatch(re.sub(r"^сроки \(периоды\) [^:.;\d]+: ", "", text, flags=re.I))
        if period and period["term"] in known_periods:
            append("Оказание услуг", period["term"], None)
            continue
        visit = re.fullmatch(
            r"исполнитель обязан (выделить специалиста[^.;]*?) (в день принятия заявки), "
            r"если (заявка принята в первой половине дня) и (не позднее следующего рабочего дня), "
            r"если (заявка принята во второй половине дня)\.", text, re.I)
        if visit:
            append(visit[1], visit[2], visit[3])
            append(visit[1], visit[4], visit[5])
            continue
        work = re.fullmatch(r"исполнитель обязан (.+?) в срок (не более \d+ (?:рабочих|календарных) дней) "
                            r"после ([^.;\d]+)\.", text, re.I)
        if work and not re.search(r"\d|за исключением", work[1], re.I):
            append(*work.groups())
            continue
        substitute = re.fullmatch(
            r"в случае, если срок (.+?) (превышает (?:более )?\d+(?:-х)? (?:рабочих|календарных) дней), "
            r"исполнитель обязан (за свой сч[её]т предоставить [^.;]+)\.", text, re.I)
        if substitute:
            append(substitute[3], substitute[2], "Продолжительность " + substitute[1])
            continue
        if not re.fullmatch(r"(?:\d+\. )?требования по порядку и срокам оказания услуг\.|"
                            r"исполнитель обязан (?:предоставить [^.;]+контактных номеров телефона[^.;]*|"
                            r"присвоить каждой заявке порядковый номер и сообщить его заказчику)\.", text, re.I):
            return []
    return events


def explicit_deadlines(task, c, context=None):
    """Распознаём только явно сформулированные события. term остаётся дословным."""
    text = re.sub(r"^\d+(?:\.\d+)*\.? ", "", " ".join(c["text"].split()))
    source = schema.Evidence(clause_id=c["id"], quote=c["text"].strip())

    def item(action, term, party="Заказчик", trigger=None, category="Приёмка"):
        return schema.Deadline(category=category, action=action, party=party, term=term,
                               day_type=None, trigger=trigger, sources=[source])

    if task == "validity":
        combined = re.fullmatch(
            r"(?:настоящий )?(контракт|договор) вступает в силу (со дня (?:его )?подписания сторонами)\. "
            rf"срок исполнения \1а сторонами: ({_DAYS}) [сc] даты начала исполнения \1а\.?", text, re.I)
        if combined:
            contract = combined[1].lower() + "а"
            return [item("Вступление в силу", combined[2], "Стороны", category="Действие договора"),
                    item(f"Исполнение {contract} обеими сторонами", combined[3], "Стороны",
                         f"Дата начала исполнения {contract}", "Исполнение")]
        signed = _SIGNED.fullmatch(text)
        if signed:
            return _signed_events(signed, item)
        warranty = re.fullmatch(r"отношения по (?:контракту|договору) прекращаются "
                                r"(по (?:завершению|окончании) гарантийного срока с уч[её]том его продлений)\.", text, re.I)
        if warranty:
            return [item("Прекращение отношений сторон", warranty[1], "Стороны", category="Действие договора")]
        result = []
        dates = _VALIDITY.match(text)
        if dates:
            try:
                datetime.strptime(dates["end"][-10:], "%d.%m.%Y")
            except ValueError:
                return []
            result.extend([item("Вступление в силу", dates["start"], "Стороны", category="Действие договора"),
                           item("Окончание срока действия", dates["end"], "Стороны", category="Действие договора")])
            text = text[dates.end():].strip()
        if text:
            if not _SURVIVAL.fullmatch(text):
                return []
            result.append(item("Сохранение обязательств", text, "Стороны",
                               "Окончание срока действия договора", "Действие договора"))
        return result

    if task == "payment":
        advance = re.fullmatch(r"(?:аванс(?:овый плат[её]ж|ирование)?) (не предусмотрен[оа]?)\."
                               r"(?: (промежуточные платежи [^.]+не предусмотрены)\.)?", text, re.I)
        if advance:
            return [item("Аванс и промежуточные платежи" if advance[2] else "Аванс",
                         advance[0] if advance[2] else advance[1], category="Оплата")]
        paid = re.fullmatch(
            r"(?:расч[её]ты [^.]+\. )?обязательства (заказчика|покупателя) по оплате(?: стоимости [^.,]+)? "
            r"считаются (?:исполненными|выполненными) (с момента (?:списания|поступления) денежных средств "
            r"(?:со?|на) (?:лицевого |расч[её]тный )?сч[её]та? \w+)(?:, указанного в статье \d+ \w+)?\."
            r"(?: при оплате \w+ обязан указать в платежном поручении дату и номер [^.]+\.)?", text, re.I)
        if paid:
            return [item("Дата оплаты", paid[2], "Заказчик" if paid[1].lower() == "заказчика" else "Покупатель",
                         category="Оплата")]
        services = re.fullmatch(
            r"оплата за фактически оказанные исполнителем услуги,? осуществляется,? в срок,? "
            rf"(не позднее {_WORK_DAYS}) после подписания сторонами актов при[её]мки оказанных услуг"
            r"(?:, путем перечисления денежных средств на расчетный счет исполнителя)?\.", text, re.I)
        if services:
            return [item("Оплата фактически оказанных услуг", services[1],
                         trigger="Подписание актов приёмки обеими сторонами", category="Оплата")]

    if task == "performance":
        if not c["id"].startswith("app") and _SERVICE_PERIOD.search(text):
            return _service_terms(text, c, context or {})
        boundary = re.fullmatch(rf"(начало|окончание) срока выполнения работ: ({_DAYS}) "
                                r"[сc] даты заключения (?:контракта|договора)\.?", text, re.I)
        if boundary:
            performer = _performer(context or {}, r"(подрядчик|исполнитель) (?:вправе|обязан|обязуется) "
                                   r"(?:досрочно )?выполнить работы\b", parent=c["id"].rpartition(".")[0])
            if not performer:
                return []
            party, evidence = performer
            event = item(boundary[1].capitalize() + " работ", boundary[2], party, "Дата заключения", "Исполнение")
            event.sources.append(evidence)
            return [event]
        early = re.fullmatch(r"подрядчик (вправе досрочно выполнить работы(?: по согласованию с заказчиком|"
                             r", предусмотренные контрактом, а заказчик принять их)?)\.", text, re.I)
        if early:
            return [item("Досрочное выполнение работ", early[1], "Подрядчик", category="Исполнение")]
        delivery = re.fullmatch(r"дата поставки (?:партии )?товара определяется "
                                r"(датой отметки заказчика в товарной накладной)\.", text, re.I)
        if delivery:
            return [item("Дата поставки", delivery[1], "Стороны", category="Исполнение")]
        signed = re.fullmatch(r"датой передачи товара считается (дата подписания покупателем товарной накладной)\.",
                              text, re.I)
        if signed:
            return [item("Дата поставки", signed[1], "Покупатель", category="Исполнение")]
        notice = re.fullmatch(r"сообщать подрядчику о недостатках, обнаруженных в ходе выполнения работ, "
                              rf"(в течение {_WORK_DAYS}) после обнаружения таких недостатков\.", text, re.I)
        parent = (context or {}).get(c["id"].rpartition(".")[0])
        if notice and parent and re.fullmatch(r"\s*(?:[\d.]+\s+)?заказчик обязан:\s*", parent["text"], re.I):
            event = item("Сообщить подрядчику о недостатках", notice[1], "Заказчик",
                         "Обнаружение недостатков в ходе работ", "Исполнение")
            event.sources.append(schema.Evidence(clause_id=parent["id"], quote=parent["text"].strip()))
            return [event]

    if task == "acceptance":
        decision = re.fullmatch(
            rf"(не позднее {_WORK_DAYS}) после получения от подрядчика документов, [^.;\d]+"
            r"заказчик рассматривает результаты и осуществляет при[её]мку выполненных работ [^.;\d]+"
            r"направляет подписанный [^.;\d]*документ о при[её]мке,? (?:или|либо) мотивированный отказ[^.;\d]*\. "
            r"в случае получения мотивированного отказа от заказчика подрядчик обязуется "
            rf"(в срок, установленный в н[её]м, но не позднее {_DAYS}), устранить (?:указанные )?недостатки"
            r"(?:/произвести доработки)?(?: за свой сч[её]т)?\.", text, re.I)
        if decision:
            return [item("Направить подписанный документ о приёмке либо мотивированный отказ", decision[1],
                         "Заказчик", "Получение документов от подрядчика"),
                    item("Устранить недостатки", decision[2], "Подрядчик", "Получение мотивированного отказа")]
        handover = re.fullmatch(
            rf"подрядчик в срок (не позднее {_WORK_DAYS}) после окончания (?:завершения )?выполнения работ,? "
            r"представляет заказчику комплект отчетной документации, [^.]+документ о при[её]мке, "
            r"подписанные подрядчиком\.", text, re.I)
        if handover:
            return [item("Передать документ о приёмке и отчётные документы", handover[1],
                         "Подрядчик", "Окончание работ")]
        posting = re.match(
            rf"подрядчик (в течение {_WORK_DAYS}) после завершения выполнения работ формирует с использованием "
            r"ЕИС, подписывает [^.]+ и размещает в ЕИС документ о при[её]мке\. Документ о при[её]мке,? должен содержать:",
            text, re.I)
        if posting and not re.search(r"\d+\s*(?:\([^)]+\)\s*)?(?:рабочих|календарных) дней", text[posting.end():], re.I):
            return [item("Разместить документ о приёмке в ЕИС", posting[1], "Подрядчик", "Завершение работ")]

    if task == "delivery":
        date = re.fullmatch(r"дата поставки товара определяется (датой передачи товара Заказчику и подписания "
                            r"им [^.]+(?:накладной|передаточного документа))\.", text, re.I)
        if date:
            return [item("Дата поставки", date[1], "Стороны", category="Исполнение")]
        hours = _CLOCK.fullmatch(text) or _HOURS.fullmatch(text)
        if hours:
            return [item("Время поставки", hours["term"], "Поставщик", category="Исполнение")]

    if task == "ownership":
        delivery = re.fullmatch(r"право собственности на товар и риск случайной гибели товара переход[ия]т "
                                r"к покупателю (с момента передачи товара покупателю по товарной накладной)\.", text, re.I)
        if delivery:
            return [item("Переход права собственности и риска", delivery[1], "Покупатель")]
        transfer = re.fullmatch(
            r"право собственности на неоплаченный товар переходит к заказчику "
            r"(с момента подписания (?:им|заказчиком) документа о при[её]мке"
            r"(?: после завершения при[её]мки по количеству и качеству)?)"
            r"(?:, указанного в пункте [\d.]+ контракта)?(?: в порядке, предусмотренном разделом \d+ контракта)?\.",
            text, re.I)
        if transfer:
            return [item("Переход права собственности на неоплаченный товар", transfer[1])]
        pickup = re.fullmatch(
            r"товар, не принятый заказчиком из-за недостатков, оста[её]тся у него на ответственном хранении\. "
            r"поставщик обязуется забрать с ответственного хранения непринятый товар "
            r"(в течение [1-9]\d*(?: \([а-яё ]+\))? (?:рабочих|календарных) дней) с момента его уведомления\.",
            text, re.I)
        if pickup:
            return [item("Забрать товар с недостатками", pickup[1], "Поставщик", "Уведомление о недостатках")]

    if task == "documents":
        posting = re.match(r"поставщик (в день поставки)(?: партии)? товара формирует с использованием "
                           r"единой информационной системы.{0,300}?и размещает в " + _EIS +
                           r" документ о при[её]мке, который должен содержать:", text, re.I)
        if posting:
            return [item("Оформить документ о приёмке в ЕИС", posting[1], "Поставщик")]
        receipt = re.fullmatch(r"датой поступления (Заказчику|Поставщику) документа о при[её]мке, "
                               r"(?:подписанного Поставщиком,|мотивированного отказа от подписания документа о при[её]мке) "
                               r"считается (дата размещения (?:такого документа|документа о при[её]мке, мотивированного отказа) "
                               r"в " + _EIS + r" в соответствии с часовой зоной, в которой расположен (Заказчик|Поставщик))[.;]?",
                               text, re.I)
        if receipt and receipt[1].lower()[:-1] == receipt[3].lower():
            party = receipt[3].capitalize()
            action = "Дата поступления документа заказчику" if party == "Заказчик" else "Дата поступления документа или отказа поставщику"
            return [item(action, receipt[2], party)]

    if task == "inspection":
        accepted = re.fullmatch(r"датой при[её]мки поставленн(?:ого товара|ой партии товара)"
                                r"(?: по соответствующему этапу)? считается (дата размещения в " + _EIS +
                                r" документа о при[её]мке, подписанного Заказчиком)\.", text, re.I)
        if accepted:
            return [item("Дата приёмки", accepted[1])]
        checks = list(_CHECK.finditer(text))
        if len(checks) != 1:
            return []
        check = checks[0]
        if re.fullmatch(r"при[её]мка поставленного товара по количеству и качеству осуществляется Заказчиком ",
                        text[:check.start()], re.I):
            action = "Принять товар по количеству и качеству"
        elif not check.start() and re.match(r", Заказчик осуществляет одно из следующих действий: "
                                              r"а\) подписывает .+б\) формирует .+мотивированный отказ", text[check.end():], re.I):
            action = "Подписать документ либо направить мотивированный отказ"
        else:
            return []
        return [item(action, check["term"], trigger="Со дня, следующего за днём поступления документа о приёмке")]
    return []
