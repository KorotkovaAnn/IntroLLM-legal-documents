"""Проверка плана по формулировке запроса до поиска и проверки полноты."""
import re


_REQUEST = re.compile(r"^(?:сравни\w*|сопостав\w*|назов\w*|укаж\w*|рассчита\w*|перечисл\w*)\b", re.I)
_NEXT = re.compile(r"(?:,\s*|\s+(?:и|а)\s+)(?=(?:(?:в|на|от|с|по|до|за)\s+)?"
                   r"(?:когда|сколько|как\w*|кто|где|куда|кому|чего|что)\b)", re.I)


def _words(text):
    return {word[:5] for word in re.findall(r"[а-яa-z]{4,}", text.casefold().replace("ё", "е"))
            if word not in {"когда", "сколько", "какой", "какая", "какие", "который", "нужно", "есть"}}


def _paired(text):
    """Восстановить общий предмет вопроса при двух разных событиях."""
    pair = re.fullmatch(r"сколько (?:времени |да[её]тся |отводится |времени да[её]тся )на (.+?) и на (.+)", text, re.I)
    if pair:
        return [f"Какой срок отведён на {event}?" for event in pair.groups()]
    pair = re.fullmatch(r"(?:сравни\w*|сопостав\w*) (.+?) за (.+?) и за (.+)", text, re.I)
    if pair and re.search(r"\b(?:пен[яиюе]|неустойк|санкци|штраф)", pair[1], re.I):
        return [f"Как рассчитывают {pair[1]} за {event}?" for event in pair.groups()[1:]]
    return []


def repair_targets(question, facts, queries):
    """Условия задачи остаются в полном запросе. Проверяем только запрошенные значения."""
    text = " ".join(question.split())
    sentences = re.split(r"(?<!\b[а-яА-Я]\.)(?<=[.?!])\s+(?=[А-ЯЁA-Z])", text)
    # Отделяем вводное условие только при явном начале самого вопроса.
    condition = re.match(r"^если (.+?),\s+(?=(?:как\w*|что|когда|сколько|где|кто)\b)", text, re.I)
    if condition and len(sentences) == 1:
        sentences = [condition[1], text[condition.end():]]
    requests = [s.rstrip(".?!") for s in sentences if s.endswith("?") or _REQUEST.match(s)]
    if not requests:
        return facts

    # У двух однородных вопросов часто один глагол. Потеря любой ветки
    # делает сравнение непроверяемым, даже если модель выдала пару общих тем.
    expanded = [_paired(s) for s in requests]
    if any(expanded):
        return [item for s, pair in zip(requests, expanded) for item in (pair or [s + "?"])]

    if (len(requests) == 1 and re.search(r"\b(?:два|2) срока\b", text, re.I)
            and re.search(r"(?:с чего|от чего|с какого .*?) (?:начина|отсчитыва)\w* каждый", text, re.I)):
        return [f"Для какого действия установлен {order} срок и с какого события он начинается?"
                for order in ("первый", "второй")]

    if not _NEXT.search(requests[0]) and re.search(r"\bпен(?:я|ю|и|ей)\b", requests[0], re.I) and re.match(
            r"^(?:сравни\w*|как начисл\w*) ", requests[0], re.I):
        roles = [role for role in ("заказчика", "поставщика", "подрядчика", "исполнителя")
                 if role[:-1] in requests[0].lower()]
        if len(roles) == 2 and (len(requests) == 1 or (
                len(requests) == 2 and re.search(r"ставк", requests[1], re.I)
                and re.search(r"сумм|баз", requests[1], re.I))):
            return [f"Какова {parameter} пени для {role}?" for role in roles
                    for parameter in ("ставка", "база расчёта")]

    if len(requests) > 1 and len(facts) < len(requests) and all(s.endswith("?") for s in sentences):
        return [s + "?" for s in requests]
    if len(requests) == 1 and (pair := re.fullmatch(
            r"(когда|в какой срок) и (куда|в какой суд|кому|каким способом) (.+)", requests[0], re.I)):
        return [f"{goal} {pair[3]}?" for goal in (pair[1], pair[2])]

    # При сравнении параметров условие может повторяться в начале каждого подвопроса.
    requested = [p.rstrip(",") + "?" for s in requests for p in _NEXT.split(s) if p]
    premises = " ".join(s for s in sentences if not s.endswith("?") and not _REQUEST.match(s))
    aligned = len(queries) == len(requested) and all(
        _words(q) & _words(r) for q, r in zip(queries, requested))
    if len(facts) < len(requested) and aligned:
        return queries
    if not premises or not facts or requests[0].lower().startswith("это "):
        return facts
    if re.search(r"\bпомимо\b", requests[0], re.I) and not any("помимо" in f.lower() for f in facts):
        return requested
    premise_words = _words(premises)
    goal_words = _words(" ".join(requests)) - premise_words
    kept = [f for f in facts if not (_words(f) & premise_words) or _words(f) & goal_words]
    if len(kept) == len(facts) and facts != [question] and len(requests) <= len(facts):
        return facts
    # Если план пересказывает вводную, полноценные поисковые вопросы
    # полезнее обрывков фраз. Проверяем, что каждый запрос имеет свою пару.
    if aligned:
        return queries
    return kept if len(kept) >= len(requested) and all(f.endswith("?") for f in kept) else requested
