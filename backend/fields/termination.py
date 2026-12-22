"""Явные основания расторжения и общие условия, указанные в других пунктах."""
import re

from .field_schemas import Evidence, Termination


def _text(clause):
    return re.sub(r"^\d+(?:\.\d+)*\.?\s+", "", " ".join(clause["text"].split()))


def _sources(clauses):
    return [Evidence(clause_id=c["id"], quote=c["text"].strip()) for c in clauses]


def _record(clauses, method, initiator, grounds=None, procedure=None, consequences=None):
    return Termination(method=method, initiator=initiator, grounds=grounds, procedure=procedure,
                       notice_period=None, effective=None, consequences=consequences, sources=_sources(clauses))


def _unique(context, pattern):
    matches = [c for c in context.values() if re.search(pattern, _text(c), re.I)]
    return matches[0] if len(matches) == 1 else None


_METHODS = re.compile(
    r"^(?:настоящ\w+ )?(?:(?:контракт|договор) может быть расторгнут|"
    r"расторжение (?:контракта|договора) допускается) по соглашению сторон,\s*по решению суда\b", re.I)
_HEADER = re.compile(r"^основания расторжения .+односторонн\w+ отказ\w* .+по инициативе "
                     r"(заказчика|покупателя|подрядчика|поставщика|исполнителя):$", re.I)
_ROLES = {"заказчика": "Заказчик", "покупателя": "Покупатель", "подрядчика": "Подрядчик",
          "поставщика": "Поставщик", "исполнителя": "Исполнитель"}
_ITEM = re.compile(r"(?:^|\s)(?:(\d+)[.)]|[-–—])\s+")


def _list(text):
    """Не делим даты, ссылки на пункты и перечни с пропущенной нумерацией."""
    parts = _ITEM.split(text.strip())
    if parts[0] or len(parts) < 5:
        return []
    numbers = parts[1::2]
    if any(numbers) and numbers != [str(i + 1) for i in range(len(numbers))]:
        return []
    items = [part.strip(" ;.") for part in parts[2::2]]
    return items if all(items) else []


def _specific(c, context):
    """Полные формулировки, где основание, обязанность или последствия явно названы."""
    text = _text(c)
    if re.fullmatch(r"в случае возникновения обстоятельств непреодолимой силы стороны вправе "
                    r"расторгнуть (?:контракт|договор), и в этом случае ни одна из сторон не вправе "
                    r"требовать возмещения убытков\.(?: \d{1,3})?", text, re.I):
        return _record([c], "Расторжение при форс-мажоре", "Стороны", "Обстоятельства непреодолимой силы",
                       consequences="Без возмещения убытков")
    fault = re.fullmatch(
        r"при расторжении (?:договора|контракта) в одностороннем порядке по вине "
        r"(исполнителя|поставщика|подрядчика)(?:, при нарушении [^.;]+)?, "
        r"(заказчик вправе предъявить требование об уплате неустоек?[^.;]+возмещении [^.;]+)\.", text, re.I)
    if fault:
        return _record([c], "Последствия расторжения", "Заказчик",
                       "Одностороннее расторжение по вине " + fault[1].lower(), consequences=fault[2])
    mandatory = re.fullmatch(r"принять решение об одностороннем отказе от исполнения "
                             r"(?:контракта|договора) в случае, если (.+?)[.;]?", text, re.I)
    parent_id = c["id"].rpartition(".")[0]
    parent = context.get(parent_id)
    if mandatory and parent and re.fullmatch(r"заказчик обязан:", _text(parent), re.I):
        siblings = {k: v for k, v in context.items() if k.rpartition(".")[0] == parent_id}
        procedure = _unique(siblings, r"^в случае принятия решения об одностороннем отказе .+заказчик "
                            r"с использованием единой информационной системы формирует решение .+подписывает .+размещает")
        if procedure:
            return _record([parent, c, procedure], "Обязательный односторонний отказ", "Заказчик",
                           mandatory[1], procedure=_text(procedure))


def explicit_terminations(context):
    """Возвращаем ID полностью разобранных пунктов и полученные из них записи."""
    for cid, c in context.items():
        text = _text(c)
        specific = _specific(c, context)
        if specific:
            yield {cid}, [specific]
            continue
        if _METHODS.match(text):
            # Оставляем исходный пункт в контексте для иных оснований и взаимных ссылок.
            scope = {k: v for k, v in context.items() if k.split(".")[0] == cid.split(".")[0]}
            court = _unique(scope, r"^требование о расторжении .{1,100} в суд только после ")
            eis = _unique(scope, r"^соглашение о расторжении .+ заключается, .+с использованием единой информационной системы")
            mutual = _record([c, eis] if eis else [c], "Соглашение сторон", "Стороны",
                             procedure="Заключить соглашение в ЕИС" if eis else None)
            if eis and "не освобождает" in _text(eis).lower() and "взаимных расчетов" in _text(eis).lower():
                mutual.consequences = "Урегулировать взаимные расчёты"
            ruling = _record([c, court] if court else [c], "Решение суда", "Любая сторона",
                             procedure=_text(court) if court else None)
            records = [mutual, ruling]
            general = re.search(r"(?:одностороннего отказа|односторонним отказом) стороны(?: договора| контракта)? от исполнения "
                                r"(?:договора|контракта) в соответствии с гражданским законодательством"
                                r"(?: РФ| Российской Федерации)?\.?$", text, re.I)
            if general:
                records.append(_record([c], "Односторонний отказ", "Любая сторона",
                                       "Согласно гражданскому законодательству"))
            yield set(), records
        header = _HEADER.match(text)
        if header:
            children = [v for k, v in context.items() if k.startswith(cid + ".")]
            if children and not any(re.search(r"срок уведомления|вступает в силу|порядок отказа",
                                              _text(v), re.I) for v in children):
                # У раздела один инициатор и общий порядок. Сохраняем весь перечень без пересказа.
                grounds = "\n".join(v["text"].strip() for v in children)
                yield {cid, *(v["id"] for v in children)}, [
                    _record([c, *children], "Односторонний отказ", _ROLES[header[1].lower()], grounds)]
            continue
        enumeration = re.search(r"принять решение об одностороннем отказе от исполнения "
                                r"(?:контракта|договора)[^:]*?в случаях(?: \([^)]*\))?:\s*(.+)$", text, re.I)
        if not enumeration:
            continue
        parent = context.get(cid.rpartition(".")[0])
        prefix = text[:enumeration.start()].strip() or (_text(parent) if parent else "")
        role = re.match(r"^(заказчик|поставщик|подрядчик|исполнитель|покупатель) вправе\b", prefix, re.I)
        parts = _list(enumeration[1])
        if not role or not parts:
            continue
        sources = [parent, c] if parent and not text[:enumeration.start()].strip() else [c]
        general = [v for v in context.values() if _METHODS.match(_text(v))
                   and re.search(r"в случае одностороннего отказа стороны", _text(v), re.I)]
        if len(general) == 1:
            sources.append(general[0])
        records = []
        for item in parts:
            evidence = list(sources)
            if "экспертиз" in item.lower() and role[1].lower() == "заказчик":
                condition = _unique(context, r"^в случае если заказчиком проведена экспертиза .+"
                                             r"одностороннем отказе .+только при условии")
                if condition:
                    evidence.append(condition)
                    item += ". " + _text(condition)
            records.append(_record(evidence, "Односторонний отказ", role[1].capitalize(), item))
        yield {cid}, records


def with_procedure(record, context):
    """Добавляем только прямо указанные общие условия отказа. Сохраняем исходные цитаты."""
    if not re.search(r"односторонн\w+ (?:отказ|расторжен)", record.method, re.I):
        return record
    sources = {s.clause_id for s in record.sources}
    if not sources or not sources.issubset(context) or any(s.startswith("app") for s in sources):
        return record
    context = {k: v for k, v in context.items() if not k.startswith("app")}
    if not any(re.search(r"односторонн\w+ (?:отказ|расторжен)|в одностороннем порядке", _text(context[k]), re.I)
               for k in sources):
        return record
    procedure = [record.procedure] if record.procedure else []
    extra = {}
    updates = {}

    def attach(c, detail=None):
        if detail:
            procedure.append(detail)
        extra[c["id"]] = c

    order = _unique(context, r"^(?:стороны вправе принять решение об одностороннем отказе .+в порядке и сроки|"
                             r"расторжение (?:договора|контракта) осуществляется в порядке|"
                             r"порядок одностороннего отказа сторонами от исполнения .+осуществляется).{0,80}стать\w+ \d+")
    if order and not re.search(r"ст(?:ать\w+|\.)\s*\d", record.procedure or "", re.I):
        detail = re.split(r"(?=в порядке и сроки)", _text(order), flags=re.I)[-1]
        attach(order, detail)
    if (record.initiator or "").casefold() == "заказчик":
        claim = _unique(context, r"^отсутствие либо наличие предварительно направленной претензии со стороны заказчика "
                                  r"не является основанием для непринятия заказчиком решения об одностороннем отказе")
        if claim and "претензи" not in (record.procedure or "").lower():
            attach(claim, "Предварительная претензия заказчика не обязательна")
    eis = _unique(context, r"решение об одностороннем расторжении .{1,40}формируется сторонами с использованием единой информационной системы")
    if eis and not re.search(r"ЕИС|единой информационной", record.procedure or "", re.I):
        attach(eis, "Оформить решение в ЕИС")
    damage = _unique(context, r"^в случае расторжения .+в связи с односторонним отказом стороны .+"
                              r"другая сторона вправе потребовать возмещения только фактически понесенного ущерба")
    if damage and not record.consequences:
        updates["consequences"] = _text(damage)
        attach(damage)
    notification = _unique(context, r"^решение стороны об одностороннем отказе от исполнения .+направляется другой стороне")
    if notification and not record.notice_period:
        period = re.search(r"в течение [^,;]+? с даты принятия (?:указанного )?решения", _text(notification), re.I)
        if period:
            updates["notice_period"] = period[0]
            attach(notification, _text(notification))
    elif notification and not record.procedure and record.notice_period in _text(notification):
        attach(notification, _text(notification))
    if not extra:
        return record
    updates["procedure"] = ". ".join(p.rstrip(". ") for p in procedure) or None
    updates["sources"] = [s for s in record.sources if s.clause_id not in extra] + _sources(extra.values())
    return record.model_copy(update=updates)
