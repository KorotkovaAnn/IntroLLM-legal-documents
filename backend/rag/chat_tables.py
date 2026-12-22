"""Подтверждённые строки приложений для чата. При неоднозначности оставляем обычную генерацию."""
import re

from ..fields.deadlines import delivery_windows, settlements
from ..fields.subject import specification_products


def _source(clause, end=None):
    quote = clause["text"][:end].rstrip()
    return dict(clause_id=clause["id"], start=clause["start"], end=clause["start"] + len(quote), quote=quote)


def _quantity(value):
    number = format(value, ",f").replace(",", " ").replace(".", ",")
    return number.rstrip("0").rstrip(",") if "," in number else number


def _label(name):
    match = re.fullmatch(r"средства бюджетных учреждений \((.+)\)", name, re.I)
    if match:
        name = match[1]
    return name[:1].upper() + name[1:]


def _funding(appendices, offsets):
    # Не суммируем разные товары, единицы или этапы. Подстроки с пустой первой
    # ячейкой объединяет тот же проверенный разбор спецификации, что и в карточке.
    specs = [c for c in appendices if re.search(r"спецификаци[яи]", c["text"][:500], re.I)
             and re.search(r"источник финансирования", c["text"], re.I)]
    if len(specs) != 1:
        return []
    clause = specs[0]
    products = specification_products(clause, offsets)
    if len(products) != 1:
        return []
    product = products[0]
    rows = product["allocations"]
    labels = [_label(" ".join(label.split())) for label, _ in rows]
    if not 2 <= len(rows) <= 12 or not all(labels) or len(set(s.casefold() for s in labels)) != len(rows):
        return []
    # Строка продолжения сама по себе не содержит названия товара и единицы.
    # Оставляем единый диапазон с заголовком и всеми слагаемыми.
    source = _source(clause, product["end"])
    if len(source["quote"]) > 3000:
        return []
    unit = product["unit"]
    if unit.casefold() in {"шт", "шт.", "штука"}:
        unit = "шт."
    amounts = [_quantity(qty) for _, qty in rows]
    total = _quantity(product["quantity"])
    split = [f"{label} — {n} {unit}".rstrip(".") for label, n in zip(labels, amounts, strict=True)]
    name = product["short_name"] or product["goods"]
    text = f"{name}. " + ". ".join(split) + f". Всего {' + '.join(amounts)} = {total} {unit}"
    return [dict(text=text, sources=[source], cells=dict(goods=name, unit=unit,
                 quantities=dict(zip(labels, amounts, strict=True)), total=total))]


ORDINALS = ("перв", "втор", "трет", "четверт", "пят", "шест", "седьм", "восьм", "девят", "десят")


def _stage_numbers(question, count):
    numbers = {int(a or b) for a, b in re.findall(
        r"\b(\d{1,4})(?:-?(?:й|го|му|м))?\s+этап\w*|\bэтап\w*\s*№?\s*(\d{1,4})\b", question)}
    for group in re.findall(r"\bэтап\w*\s*№?\s*(\d{1,4}(?:(?:,\s*| и )\d{1,4})+)", question):
        numbers.update(map(int, re.findall(r"\d+", group)))
    for i, stem in enumerate(ORDINALS, 1):
        if re.search(rf"\b{stem}\w*\s+(?:(?:и|или)\s+\w+\s+)?(?:этап|парти|поставк)", question):
            numbers.add(i)
    if re.search(r"\b(?:последн|заключительн)\w*\s+(?:этап|парти|поставк)", question):
        numbers.add(count)
    if re.search(r"\b(?:все\w*|кажд\w*)\s+этап|по этапам\b", question):
        numbers.update(range(1, count+1))
    return sorted(numbers) if 0 < len(numbers) <= 10 and min(numbers) >= 1 and max(numbers) <= count else []


def _payment(clauses):
    candidates = [c for c in clauses if re.search(r"срок\s+оплаты\s+по\s+каждому\s+этапу", c["text"], re.I)]
    if len(candidates) != 1:
        return []
    clause = candidates[0]
    for record in settlements({clause["id"]: clause}):
        if record.action == "Оплата каждого этапа":
            return [dict(text=f"Оплата каждого этапа — {record.term} с даты подписания заказчиком документа о приёмке.",
                         sources=[_source(clause)], cells=dict(term=record.term, trigger=record.trigger))]
    return []


def _schedule(question, appendices, clauses, offsets):
    schedules = [c for c in appendices if re.search(r"график\s+постав", c["text"][:500], re.I)]
    if len(schedules) != 1:
        return []
    windows = delivery_windows(schedules[0], offsets)
    numbers = _stage_numbers(question, len(windows))
    if not numbers:
        return []
    parts = []
    include_end = re.search(r"приемк|оплат|заверш|окончани\w* этап|исполнени\w* этап", question)
    for number in numbers:
        window = windows[number - 1]
        stage = f"Этап {number}" + (" (последний)" if number == len(windows) else "")
        text = f'{stage} — поставка с {window["start"]} по {window["end"]}.'
        if include_end:
            text += f' Срок завершения этапа {number} с приёмкой и оплатой — {window["completion"]}.'
        parts.append(dict(text=text, sources=[window["source"]],
                          cells={k: v for k, v in window.items() if k != "source"}))
    if "оплат" in question:
        parts.extend(_payment(clauses))
    return parts


def read_contract_tables(question, clauses, offsets=()):
    """Инструмент Classic. Извлекает данные только из текущего договора, без доступа к эталону."""
    q = " ".join(question.casefold().replace("ё", "е").split())
    funding = re.search(r"источник|омс\b|субсиди|финансирован", q) and re.search(
        r"сколько|количеств|объем|сложить|суммарн", q)
    schedule = re.search(r"\b(?:поставк|поставить|отгруз|график|парти)", q) and re.search(
        r"\b(?:срок|числ|дат|когда|график|период|запланир|начал|окончан|заверш)", q)
    if not (funding or schedule):
        return []
    appendices = [c for c in clauses if c["id"].startswith("app")]
    parts = []
    if funding and not re.search(r"рубл|оплат|денег|стоимост|денежн|\bцен[ауы]", q):
        parts.extend(_funding(appendices, offsets))
    if schedule:
        parts.extend(_schedule(q, appendices, clauses, offsets))
    return parts
