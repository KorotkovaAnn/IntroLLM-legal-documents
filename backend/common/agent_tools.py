"""Чтение пунктов и результатов инструментов для чата и агента рисков."""
from langchain_core.messages import ToolMessage

PAGE_SIZE = 6000


def tool_results(messages, name):
    """Только успешные ответы инструментов текущего запуска графа."""
    for msg in messages:
        if isinstance(msg, ToolMessage) and msg.name == name and msg.status == "success":
            yield msg.artifact


def clause_page(clauses, clause_id, offset=0):
    clause = clauses.get(clause_id)
    if not clause or not 0 <= offset < len(clause["text"]):
        return None
    end = offset + PAGE_SIZE
    return {"clause_id": clause_id, "text": clause["text"][offset:end], "offset": offset,
            "next_offset": end if end < len(clause["text"]) else None}
