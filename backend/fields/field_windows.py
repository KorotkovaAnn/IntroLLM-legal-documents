"""Короткие контексты для LLM с абсолютными координатами исходных фрагментов."""
import re

from .field_tasks import DEADLINE_CATEGORIES, TASKS

LIMIT = 2400
_DURATION = re.compile(
    r"\b(?:в течени[еи]|по прошествии|не позднее|в срок|в день|со дня|с момента|"
    r"с даты|до полного|ежемесячно|первой половине дня|следующ\w* (?:рабоч\w* )?дн\w*|"
    r"срок\w* (?:гарант\w*|оказания|исполнения|при[её]мки|действия)|гарантийн\w+ срок)\b|"
    r"\d+(?:-\w+)?(?:\s*\([^)\n]{1,30}\))?\s*(?:(?:рабоч|банковск|календарн)\w+\s+)?"
    r"(?:дн\w*|день|час\w*|месяц\w*|недел\w*|суток|лет)\b|"
    r"\d{1,2}:\d{2}|\d{1,2}[./]\d{2}[./]\d{4}|\d{1,2}\s+[а-яё]{3,10}\s+\d{4}\b", re.I)
_PATTERNS = {t.key: re.compile(t.pattern, re.I) for t in TASKS["liability"]}
_PATTERNS["setoff"] = _PATTERNS["exceptions"]
_VALID = re.compile(r"вступа\w+ в силу|действует (?:по|до|с )|срок действия (?:настоящ\w+ )?(?:договора|контракта)", re.I)
_CAP = re.compile(r"общая сумма.{0,60}штраф|размер.{0,40}не может превышать", re.I)


def fragment(c, start, end):
    return dict(c, start=c["start"] + start, end=c["start"] + end, text=c["text"][start:end])


def paragraph_windows(c, task):
    """Объединяем близкие абзацы, пропуская длинные части перечней без условий."""
    text = c["text"]
    signal = _PATTERNS.get(task, _DURATION)
    if task in ("schedule", "validity"):
        signal = re.compile(next(t.pattern for t in TASKS["deadlines"] if t.key == task) +
                            "|" + _DURATION.pattern, re.I)
    spans = []
    for m in re.finditer(r"[^\n]+", text):
        if not signal.search(m[0]):
            continue
        a, b = m.span()
        if spans and a - spans[-1][1] <= 480 and b - spans[-1][0] <= LIMIT:
            spans[-1] = (spans[-1][0], b)
        else:
            spans.append((a, b))
    # В обычном длинном пункте сохраняем весь текст. Для приложения без
    # временных условий не передаём многотысячный прайс-лист из-за года в шапке.
    if not c["id"].startswith("app"):
        spans = [(0, len(text))]
    for a, b in spans:
        while b - a > LIMIT:
            edge = text.rfind("\n", a + LIMIT // 2, a + LIMIT)
            if edge < 0:
                edge = text.rfind(" ", a + LIMIT // 2, a + LIMIT)
            if edge < 0:
                edge = a + LIMIT
            yield fragment(c, a, edge)
            a = edge - 180
        yield fragment(c, a, b)


def _packs(items):
    batch = {}
    used = 0
    for cid, c in items:
        if batch and (used + len(c["text"]) > LIMIT or len(batch) >= 4):
            yield batch
            batch, used = {}, 0
        batch[cid] = c
        used += len(c["text"])
    if batch:
        yield batch


def windows(task, subset):
    """Разбиваем только запросы модели. Правила всегда получают исходные пункты."""
    if not subset:
        return
    if task not in DEADLINE_CATEGORIES and task not in _PATTERNS:
        yield subset
        return
    short = {}
    for cid, c in subset.items():
        if len(c["text"]) > LIMIT:
            for piece in paragraph_windows(c, task):
                yield {cid: piece}
        elif cid.startswith("app") and len(subset) > 1 and task in {"acceptance", "performance", "payment"}:
            if _DURATION.search(c["text"]) and not re.search(r"(?im)^\s*(?:«?форма акта|акт\s*$)", c["text"][:230]):
                yield {cid: c}
        else:
            short[cid] = c
    if not short:
        return
    if task in ("acceptance", "performance"):
        # Срок и начало гарантии могут задаваться соседними пунктами.
        warranties = {}
        for cid, c in short.items():
            if re.search(r"гарантийн\w+ (?:срок|обязательств)|срок гарант", c["text"], re.I):
                warranties.setdefault(cid.split(".")[0], {})[cid] = c
        for linked in warranties.values():
            if len(linked) > 1:
                yield from _packs(linked.items())
                for cid in linked:
                    short.pop(cid)
    if task == "penalties":
        for cid, c in short.items():
            if not re.search(r"обеспечени\w+ исполнения", c["text"], re.I):
                continue
            links = re.findall(r"(?:раздел\w*|стать\w*)\s+(\d+)\s+(?:контракт|договор)", c["text"], re.I)
            for i, v in short.items():
                if i != cid and i.split(".")[0] in links and re.search(r"пеня начисляется", v["text"], re.I):
                    if len(c["text"]) + len(v["text"]) <= LIMIT:
                        yield {cid: c, i: v}
    if task == "fines":
        for cid, c in list(short.items()):
            children = {i: v for i, v in short.items() if i.startswith(cid + ".")}
            if cid in short and children and len(children) < 4 and (
                    len(c["text"]) + sum(len(q["text"]) for q in children.values()) <= LIMIT):
                yield {cid: c, **children}
                for i in (cid, *children):
                    short.pop(i)
    if task == "validity":
        for cid, c in list(short.items()):
            if _VALID.search(" ".join(c["text"].split())) and not re.search("отказ|расторжен", c["text"], re.I):
                yield {cid: short.pop(cid)}
    if task in ("acceptance", "payment", "performance"):
        for cid, c in list(short.items()):
            if len(c["text"]) >= 1000 or (len(_DURATION.findall(c["text"])) >= 2 and len(short) > 1):
                yield {cid: short.pop(cid)}
    if task == "penalties":
        for cid, c in list(short.items()):
            if re.search(r"пеня начисляется", c["text"], re.I) and len(c["text"]) > 900:
                yield {cid: short.pop(cid)}
    if task == "fines":
        caps = {cid: c for cid, c in short.items() if _CAP.search(c["text"]) and len(c["text"]) < 400}
        for cid, c in list(short.items()):
            if cid in caps or not re.search(r"рубл|руб\.|процент|%|штраф.{0,30}размер", c["text"], re.I):
                continue
            group = {cid: short.pop(cid)}
            group.update((i, v) for i, v in caps.items() if cid.split(".")[0] == i.split(".")[0])
            yield from _packs(group.items())
    yield from _packs(short.items())


def details(subset):
    return dict(candidate_ids=list(subset),
                context_chars=sum(len(c["text"]) for c in subset.values()),
                ranges={cid: [c["start"], c["end"]] for cid, c in subset.items()})


def instruction(task, prompt):
    if task not in DEADLINE_CATEGORIES:
        return prompt
    return (prompt +
            " Разбери каждый пункт. Для каждого действия и каждого условия своё событие. "
            "В term скопируй точный срок или событие из текста, в trigger — от чего его считать, "
            "в party — роль обязанной стороны как в договоре. Пиши по-русски. "
            "Различай направление документа и его получение. В sources дай дословную цитату и ID. "
            "Срок может определяться событием без числа.")
