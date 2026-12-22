"""Локальная проверка выдержек, которыми внешний Judge обосновал зачёт."""
import re

from ..common.normalization import canonical, normalized


def _normal(text):
    return " ".join(text.casefold().replace("ё", "е").split())


# Границы чисел важны и внутри дат, дробей, времени и сумм с пробелами.
NUMBER = re.compile(r"[-+]?\d+(?: \d{3}\b)*(?:[.,:/]\d+)*(?: ?%)?")


def in_answer(snippet, texts):
    """Выдержка должна целиком встречаться в одной части ответа."""
    needle = _normal(snippet)
    if not re.search(r"\w", needle):
        return False
    pattern = (r"(?<!\w)" if needle[0].isalnum() else "") + re.escape(needle)
    if needle[-1].isalnum():
        pattern += r"(?!\w)"
    for text in texts:
        text = _normal(text)
        for match in re.finditer(pattern, text):
            if not any(n.start() < edge < n.end() for n in NUMBER.finditer(text)
                       for edge in match.span()):
                return True
    return False


def party_aliases(doc):
    """Разрешаем только варианты имён одной стороны из разметки документа."""
    aliases = {}
    for row in doc.get("fields", []):
        if row["group"] != "parties":
            continue
        names = [name for name in row.get("accepted_names", []) if name]
        options = [*names, *(s for name in names for s in re.findall("«([^»]+)»", name))]
        for name in names:
            for title in re.findall("«([^»]+)»", name):
                aliases[normalized(title)] = options
    return aliases


def name_options(claim, aliases):
    return [aliases.get(normalized(title), [title])
            for title in re.findall("«([^»]+)»", claim)]


def answer_spans(texts):
    """Модель выбирает ключи, сами выдержки всегда берём из исходного ответа."""
    spans = {}
    for text in texts:
        for sentence in re.split(r"(?<=[.!?])\s+(?=[А-ЯЁA-Z])|[\r\n]+", text.strip()):
            if sentence.strip():
                spans[f"A{len(spans)+1}"] = sentence.strip()
    return spans


def requirements(claim):
    """Разделяем однородные требования, сохраняя один балл за исходный факт."""
    parts = re.split(r"\s+и\s+(?=\w+(?:ть|ти|чь)\s)", claim, flags=re.I)
    if len(parts) > 1 and all(re.match(r"^\w+(?:ть|ти|чь)\s", p, re.I) for p in parts):
        return parts
    # «По ... N шт., по ... M шт.» и похожие перечисления с самостоятельными величинами.
    parts = re.split(r"(?:,\s+|\s+и\s+)(?=по\s)", claim, flags=re.I)
    if len(parts) > 1 and all(re.match(r"по\s+.+\d", p, re.I) for p in parts):
        return parts
    # Для общего отрицания проверяем каждый предмет отдельно.
    gap = re.fullmatch(r"(.*?\bне (?:установлены|указаны|приведены)) (.+) и (.+?)\.?", claim, re.I)
    if gap:
        return [f"{gap[1]} — {part}" for part in gap.groups()[1:]]
    return [claim]


# У двух действий может быть одна общая фраза. Она должна называть оба действия.
PROCEDURE = (
    (r"\bпереговор", r"\b(?:переговор|обсуди|обсужд|согласительн)"),
    (r"\bпретензи", r"\b(?:претензи|досудебн\w* требован)"),
)


# Для факта о пробеле в документе одного упоминания события недостаточно.
GAP = re.compile(r"\b(?:не (?:указан|уточнен|приведен|заполнен|внесен|установлен)\w*|"
                 r"нельзя|данных .* нет|(?:данные|сведения) .*отсутствуют)\b")
# «Не позднее» и «без НДС» сами по себе не сообщают о недостающих данных.
NEGATIVE = re.compile(r"\b(?:не (?:указ|уточн|привед|заполн|внес|установ|найд|наш|определ|извест|содерж|"
                      r"предусмотр|пропис|простав|раскры|следу|отраж|представ)\w*|"
                      r"без (?:указания|уточнения|значения)|нет|нельзя|отсутств\w*|невозмож\w*|неизвест\w*|"
                      r"неопредел\w*|неясн\w*|пуст\w*|пропуск\w*|недостаточ\w*|незаполн\w*)\b")
DAY_TYPES = {"рабоч": r"раб(?:оч\w*)?", "календарн": r"кал(?:енд(?:арн\w*)?)?", "банковск": r"банк(?:овск\w*)?"}
ARTICLE = re.compile(r"\b(?:стать\w+|ст\.)\s*(\d+(?:\.\d+)*)")


def typed_days(term):
    return {(days, kind) for kind, word in DAY_TYPES.items()
            for days in re.findall(rf"\b(\d+) (?:{word}) (?:день|дн\w*)\b", term)}


def evidence_error(claim, excerpts, texts, aliases):
    if not excerpts or not all(s.strip() for s in excerpts):
        return "missing_evidence"
    if not all(in_answer(s, texts) for s in excerpts):
        return "not_in_answer"
    for options in name_options(claim, aliases):
        if not any(f" {normalized(name)} " in f" {normalized(s)} " for name in options for s in excerpts):
            return "missing_name"
    if GAP.search(_normal(claim)) and not any(NEGATIVE.search(_normal(s)) for s in excerpts):
        return "missing_explicit_gap"
    proof = " ".join(excerpts)
    # При наличии явных количеств нельзя зачесть значение из соседней строки.
    quantities = re.findall(r"\b(\d+) (?:шт|штук\w*|единиц\w*|капсул\w*|упаков\w*)\b", normalized(claim))
    if quantities and re.search(r"\d", proof) and not set(quantities) <= set(normalized(proof).split()):
        return "missing_quantity"
    if re.match(r"^\w+(?:ть|ти|чь)\s", _normal(claim)):
        for required, mention in PROCEDURE:
            if re.search(required, _normal(claim)) and not re.search(mention, _normal(proof)):
                return "missing_action"
    if not set(ARTICLE.findall(_normal(claim))) <= set(ARTICLE.findall(_normal(proof))):
        return "missing_article"
    # Сравниваем только явно заданные сроки. Учитываем числа прописью и «7 (семи)».
    expected = typed_days(canonical("term", claim))
    if expected:
        term = canonical("term", proof)
        periods = typed_days(term)
        if periods and not expected <= periods:
            return "missing_duration"
        # Допускаем раздельное описание, например «Срок 7 дней. Дни рабочие».
        if not periods:
            for days, kind in expected:
                if days not in term.split() or not re.search(rf"\b{DAY_TYPES[kind]}\b", term):
                    return "missing_duration"
    return None
