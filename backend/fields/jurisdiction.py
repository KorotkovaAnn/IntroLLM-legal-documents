"""Подсудность и досудебный порядок. Для неоднозначных условий оставляем исходный запрос."""
import re

from .field_schemas import DisputeRule, Evidence
from .field_tasks import REFERENCE


_DISPUTES = re.compile(
    r"\b(?:разрешени|урегулировани|рассмотрени)\w*\s+(?:споров|разногласий)\b"
    r"|\bпретензионн\w*\s+поряд\w*\b", re.I)
_PRETRIAL = re.compile(r"переговор|претензи|досудебн", re.I)
_COURT = re.compile(
    r"\bв арбитражн(?:ом суде|ый суд) (?P<place>[^.;]{2,180}?)"
    r"(?= в соответствии с |[.;]|$)", re.I)
_HEARING = re.compile(r"рассмотрени[еяю]|разрешаются|рассматриваются|переда[её]тся", re.I)

CLAIM_TASK = (
    "Суд уже извлечён. Верни только одну запись «До обращения в суд», если есть такие условия. "
    "Объедини переговоры, обязательность претензии, способ отправки, последствия молчания. "
    "Сохрани различие между «может» и «обязан». Проверь пункты по ссылкам. В response_term укажи "
    "срок именно ответа на претензию, вид дней и событие отсчёта. Если срока нет, укажи null. "
    "Для каждого условия приведи отдельную дословную цитату. Если досудебный порядок не указан, верни пустой список."
)


def dispute_context(clauses, routed, pattern):
    """Включаем условия направления претензии из пунктов, на которые прямо ссылается договор."""
    ids = {c["id"] for c in clauses if c["id"] in routed or _DISPUTES.search(c["section"] or "")
           or re.search(pattern, c["text"], re.I | re.S)}
    links = {ref for c in clauses if c["id"] in ids and _PRETRIAL.search(c["text"])
             for ref in REFERENCE.findall(c["text"])}
    return {c["id"]: c for c in clauses if c["id"] in ids or c["id"] in links}


def explicit_court(context):
    matches = []
    for c in context.values():
        text = " ".join(c["text"].split())
        for match in _COURT.finditer(text):
            before = text[:match.start()].rsplit(".", 1)[-1]
            place = match["place"]
            if not _HEARING.search(before) or re.search(r"\b(?:не|кроме|исключая)\b.{0,30}$", before, re.I):
                return None
            if re.search(r"\b(?:либо|или|кроме|если|за исключением)\b", place, re.I):
                return None
            if not re.search(r"\b(?:области|края|республики|города|округа|по месту)\b", place, re.I):
                return None
            matches.append((c, place))
    if len(matches) != 1:
        return None
    clause, location = matches[0]
    return DisputeRule(kind="Суд", rule="Арбитражный суд " + location, response_term=None,
                       sources=[Evidence(clause_id=clause["id"], quote=clause["text"].strip())])
