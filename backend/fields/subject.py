"""Выбор источников предмета и разбор товарных таблиц с привязкой к исходному тексту."""
import re
from decimal import Decimal

from . import field_schemas as schema

SUBJECT = re.compile(r"\bпредмет\b", re.I)
SCOPE = re.compile(r"предметом|обязу\w*.{0,110}(?:постав|переда|выполн|оказ)|"
                   r"принимает на себя обязательств|приобретает у поставщика", re.I | re.S)
SPEC = re.compile(r"спецификаци[яи]|наименование товара|перечень товар|номенклатура товар", re.I)
GUIDE = (
    "Определи предмет по разделу договора и приложению. Для услуг укажи исполнителя, заказчика, "
    "виды услуг и обслуживаемый объект, не перечисляй расценки и модели оборудования. Для работ "
    "укажи подрядчика, заказчика, работу, объект и передаваемый результат. Для поставки перечисли "
    "каждую товарную позицию отдельно, сохраняя марки и характеристики. Количество бери из колонки "
    "количества, единицу из колонки единиц, не из описания упаковки. Укажи роли так, как в договоре. "
    "Дай цитату из основного пункта и для каждой позиции цитату из её строки спецификации."
)


def subject_contexts(clauses, routed):
    core = {c["id"]: c for c in clauses if not c["id"].startswith("app")
            and (c["id"] == "preamble" or SUBJECT.search(c["section"] or ""))}
    if not any(cid != "preamble" for cid in core):
        core.update((c["id"], c) for c in clauses if not c["id"].startswith("app")
                    and SCOPE.search(c["text"]))
    if not any(cid != "preamble" for cid in core):
        core.update((c["id"], c) for c in clauses if c["id"] in routed and not c["id"].startswith("app"))
    scope = " ".join(c["text"] for cid, c in core.items() if cid != "preamble")
    service = re.search(r"оказани[еюя]\s+услуг|оказывать\s+услуги|выполн\w*.{0,90}работ", scope, re.I | re.S)
    goods = re.search(r"поставк\w*\s+товар|товар\w*.{0,80}спецификац|приобретает у поставщика", scope, re.I | re.S)
    specs = {c["id"]: c for c in clauses if c["id"].startswith("app") and SPEC.search(c["text"][:600])
             and not re.search(r"график постав|календарн\w* план", c["text"][:300], re.I)}
    if service and not goods:
        # Прайс-лист с сотнями услуг не должен вытеснить формулировку предмета.
        specs = {}
    if not specs and not service:
        specs = {c["id"]: c for c in clauses if c["id"].startswith("app") and c["id"] in routed
                 and re.search(r"кол-во|количество|единиц\w* измерения", c["text"], re.I)}
    if core or specs:
        yield "subject", GUIDE, {**core, **specs}


def column(header, regex):
    return next((i for i, cell in enumerate(header) if re.search(regex, cell, re.I)), None)


def old_rows(clause, bounds):
    """Декодируем заголовок и строки только при согласованной ширине таблицы."""
    offset = clause["start"]
    if bounds[0] < offset or bounds[-1] > clause["end"]:
        return
    cuts = [p - offset for p in bounds]
    cells = [clause["text"][a:b].strip() for a, b in zip(cuts, cuts[1:])]
    # В DOC после последней ячейки каждой строки идёт пустой маркер.
    stop = next((i for i in range(1, len(cells)) if not cells[i]), None)
    if stop is None:
        return
    header = cells[:stop]
    start = next((i for i in range(stop, len(cells)) if cells[i] == "1" and not cells[i-1]), None)
    if start is None:
        return
    width = len(header)
    if cells[start:start+3] == ["1", "2", "3"]:
        end = start
        while end < len(cells) and cells[end] == str(end-start+1):
            end += 1
        width = end - start
        # Объединённые колонки ЕСКЛП раскрываются в подзаголовке.
        subheader = cells[start-width-1:start-1]
        if len(subheader) != width or column(subheader, "непатентованное") is None:
            return
        header = subheader
        total = column(header, "^итого$")
        if total is None or total + 1 >= width or header[total+1]:
            return
        header[total+1] = "Количество"
        start = end + 1
    if (len(cells)-start+1) % (width+1):
        return
    starts = range(start, len(cells), width + 1)
    if any(cells[i-1] for i in starts):
        return
    for i in starts:
        yield header, cells[i:i+width], cuts[i], cuts[i+width]


def pipe_rows(clause):
    """Таблицы DOCX, уже размеченные парсером."""
    header = None
    rows = []
    for m in re.finditer(r"^(?:\|.*|\+(?:-+\+)+)[ \t]*$", clause["text"], re.M):
        if m[0].startswith("+"):
            header = None
            continue
        if not m[0].rstrip().endswith("|"):
            return []
        cells = [v.strip() for v in m[0].strip()[1:-1].split("|")]
        if header is None:
            if column(cells, r"^(?:количество|кол-во)") is None:
                continue
            if rows:
                return []
            header = cells
            continue
        if len(cells) != len(header):
            return []
        if re.match(r"^(итого|всего)\b", cells[0], re.I):
            header = None
            continue
        if not rows and (cells == [str(i+1) for i in range(len(header))]
                         or (not cells[0] and column(cells, "непатентованное") is not None)):
            continue
        rows.append((header, cells, m.start(), m.end()))
    return rows


def read_products(rows):
    items = []
    for header, cells, start, end in rows:
        name = column(header, r"^(?:наименование|товары\b|непатентованное)|международное непатентованное")
        unit = column(header, r"^ед(?:иниц\w*|\.)\s*изм")
        qty = column(header, r"^(?:количество|кол-во)")
        if name is None or qty is None:
            return []
        if unit is None and column(header, "непатентованное") is not None:
            unit = column(cells[:qty], r"^(?:шт\.?|штука|капсула|флакон)(?:\s|$)")
        if unit is None or not re.fullmatch(r"\d+(?:[ \xa0]\d{3})*(?:[.,]\d+)?", cells[qty]):
            return []
        quantity = Decimal("".join(cells[qty].split()).replace(",", "."))
        if quantity <= 0:
            return []
        funding = column(header, "источник финансирования")
        allocation = (cells[funding], quantity) if funding is not None else None
        if not cells[0] and items and not cells[name] and allocation is not None:
            if cells[unit] and cells[unit] != items[-1]["unit"]:
                return []
            items[-1]["quantity"] += quantity
            items[-1]["allocations"].append(allocation)
            items[-1]["end"] = end
            continue
        if cells[0].rstrip(".") != str(len(items)+1):
            return []
        goods = cells[name]
        if not goods and (fallback := column(header, "группа товара")) is not None:
            goods = cells[fallback]
        if (detail := column(header, "^наименование товара.*регистрационным удостоверением")) is not None and cells[detail]:
            goods = cells[detail]
        if not goods or not cells[unit]:
            return []
        u = cells[unit]
        if re.fullmatch(r"штука\s*\(капсула\)", u, re.I):
            u = "капсула"
        items.append(dict(goods=" ".join(goods.split()), short_name=" ".join(cells[name].split()),
                          unit=u, quantity=quantity, start=start, end=end,
                          allocations=[allocation] if allocation else []))
    return items


def specification_products(clause, table_offsets):
    tables = [bounds for bounds in table_offsets if len(bounds) > 4 and clause["start"] <= bounds[0] < clause["end"]]
    if len(tables) > 1:
        return []
    rows = old_rows(clause, tables[0]) if tables else pipe_rows(clause)
    products = read_products(rows)
    declared = re.search(r"всего наименований\s+(\d+)", clause["text"], re.I)
    if declared and declared[1].lstrip("0") != str(len(products)):
        return []
    return products


def supplies(context, table_offsets):
    """В непонятной или неполной таблице оставляем разбор модели."""
    scope = next((c for cid, c in context.items() if cid != "preamble" and not cid.startswith("app")
                  and re.search(r"поставк|поставщик|передать.{0,100}товар", c["text"], re.I | re.S)), None)
    if scope is None:
        return []
    declarations = scope["text"] + " " + context.get("preamble", {}).get("text", "")
    if not re.search(r"\bпоставщик", declarations, re.I):
        return []
    roles = [role for role, pattern in (("Покупатель", r"\bпокупател"), ("Заказчик", r"\bзаказчик"))
             if re.search(pattern, declarations, re.I)]
    if len(roles) != 1:
        return []
    sources = [schema.Evidence(clause_id=scope["id"], quote=scope["text"].strip())]
    if "preamble" in context and not all(re.search(stem, scope["text"], re.I)
                                          for stem in ("поставщик", roles[0].rstrip("ь"))):
        sources.append(schema.Evidence(clause_id="preamble", quote=context["preamble"]["text"].strip()))
    records = []
    for cid, clause in context.items():
        if not cid.startswith("app"):
            continue
        products = specification_products(clause, table_offsets)
        if not products:
            return []
        for product in products:
            a, b = product.pop("start"), product.pop("end")
            quote = clause["text"][a:b].rstrip()
            record = schema.Supply(kind="Поставка товара", supplier="Поставщик", recipient=roles[0],
                                   goods=product["goods"], unit=product["unit"],
                                   quantity=str(product["quantity"]),
                                   sources=sources)
            # Соседние строки в TXT могут соприкасаться цифрами. Позиции надёжнее поиска по подстроке.
            source = dict(clause_id=cid, quote=quote, start=clause["start"] + a,
                          end=clause["start"] + a + len(quote))
            records.append((record, source))
    return records
