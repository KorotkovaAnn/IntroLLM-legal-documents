"""Договоры, разметка и общие настройки оценки."""
import hashlib
import os

from dotenv import dotenv_values

from backend.common import ROOT
from backend.common.parsers import extract_document

GOLD = ROOT / "data/evaluation/contract_eval_v1.json"
RESULTS = ROOT / "eval/results"


def select_documents(documents, limit, ids=None):
    if ids:
        by_id = {d["id"]: d for d in documents}
        unknown = set(ids) - by_id.keys()
        if unknown:
            raise ValueError("Нет договора " + ", ".join(sorted(unknown)))
        return [by_id[i] for i in dict.fromkeys(ids)]
    if limit is not None and not 1 <= limit <= len(documents):
        raise ValueError(f"--limit должен быть от 1 до {len(documents)}")
    return documents[:limit]


def load_document(doc, folder):
    path = folder / doc["filename"]
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != doc["file_sha256"]:
        raise ValueError("Исходный файл отличается от размеченного.")
    _, extracted = extract_document(path.name, raw)
    text = extracted.text
    if hashlib.sha256(text.encode()).hexdigest() != doc["text_sha256"]:
        raise ValueError("Текст изменился. Перед оценкой обновите координаты эталонных цитат.")
    return extracted


def fraction(correct, total):
    return f"{correct}/{total} ({correct / total:.1%})" if total else "—"


def model_settings():
    settings = {**dotenv_values(ROOT / ".env"), **os.environ}
    url = (settings.get("JUDGE_BASE_URL") or settings.get("LLM_BASE_URL") or "").rstrip("/")
    model = settings.get("JUDGE_MODEL") or settings.get("LLM_MODEL")
    token = settings.get("JUDGE_API_KEY")
    if url == (settings.get("LLM_BASE_URL") or "").rstrip("/"):
        token = token or settings.get("LLM_API_KEY")
    if not url or not model:
        raise ValueError("Укажите JUDGE_BASE_URL и JUDGE_MODEL либо настройки LLM в .env")
    return url, model, token
