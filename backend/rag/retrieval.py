"""Индекс и гибридный поиск в границах одной загрузки договора."""
import hashlib
import os
import re
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass, field
from functools import lru_cache
from threading import Lock
from urllib.parse import urlsplit

import httpx
import numpy as np
from dotenv import dotenv_values
from rank_bm25 import BM25Okapi

from ..common import DATA_DIR, DEMO_DIR, DEMO_ID, ROOT, TEXT_DIR
from ..common.llm_client import local_server
from ..common.segment import Clause, segment_text

DB = DATA_DIR / "rag.sqlite3"
LOCKS = [Lock() for _ in range(32)]
CHUNK = 1800
OVERLAP = 180
DDL = """CREATE TABLE IF NOT EXISTS fragments (
    document_id TEXT NOT NULL, model TEXT NOT NULL, version TEXT NOT NULL,
    clause_id TEXT NOT NULL, section TEXT NOT NULL, start INTEGER NOT NULL, end INTEGER NOT NULL,
    search_text TEXT NOT NULL, vector BLOB NOT NULL,
    PRIMARY KEY (document_id, model, version, start)
)"""


class IndexUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class Embedder:
    url: str
    model: str
    provider: str = "ollama"
    api_key: str = field(default="", repr=False)
    revision: str = "1"

    @classmethod
    def configured(cls):
        config = {**dotenv_values(ROOT / ".env"), **os.environ}
        provider = (config.get("EMBEDDING_PROVIDER") or "ollama").strip().lower()
        if provider == "ollama":
            return cls(config.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/"),
                       config.get("OLLAMA_EMBED_MODEL", "bge-m3:latest"))
        if provider != "openai":
            raise IndexUnavailable("Укажите EMBEDDING_PROVIDER=ollama или EMBEDDING_PROVIDER=openai.")
        required = ("EMBEDDING_BASE_URL", "EMBEDDING_MODEL", "EMBEDDING_API_KEY")
        missing = [key for key in required if not (config.get(key) or "").strip()]
        if missing:
            raise IndexUnavailable("Заполните в .env: " + ", ".join(missing))
        url = config["EMBEDDING_BASE_URL"].strip().rstrip("/")
        try:
            parts = urlsplit(url)
            if (parts.scheme not in ("http", "https") or not parts.hostname or parts.username is not None
                    or parts.query or parts.fragment or parts.path.endswith("/embeddings")):
                raise ValueError
        except ValueError:
            raise IndexUnavailable("Проверьте EMBEDDING_BASE_URL. Нужен базовый URL без /embeddings и ключа.") from None
        return cls(url, config["EMBEDDING_MODEL"].strip(), provider=provider,
                   api_key=config["EMBEDDING_API_KEY"].strip(), revision=config.get("EMBEDDING_REVISION") or "1")

    def version(self):
        if self.provider == "openai":
            # У совместимого API нет аналога digest Ollama. Ключ доступа в индекс не входит.
            identity = f"{self.url}\n{self.model}\n{self.revision}"
            return "openai:" + hashlib.sha256(identity.encode()).hexdigest()
        try:
            response = httpx.get(self.url + "/api/tags", timeout=5, trust_env=not local_server(self.url))
            response.raise_for_status()
            name = self.model if ":" in self.model.split("/")[-1] else self.model + ":latest"
            for item in response.json()["models"]:
                if item["name"] == name and item["digest"]:
                    return item["digest"]
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
            raise IndexUnavailable("Не удалось получить список моделей Ollama. Проверьте OLLAMA_BASE_URL.") from exc
        raise IndexUnavailable(f"В Ollama отсутствует модель {self.model}.")

    def _openai_embeddings(self, inputs):
        response = httpx.post(self.url + "/embeddings", headers={"Authorization": f"Bearer {self.api_key}"},
                              json={"model": self.model, "input": inputs, "encoding_format": "float"},
                              timeout=httpx.Timeout(120, connect=5), trust_env=not local_server(self.url))
        response.raise_for_status()
        # Ответ может прийти в другом порядке. Каждому фрагменту нужен ровно один вектор.
        rows = sorted(response.json()["data"], key=lambda row: row["index"])
        if [row["index"] for row in rows] != list(range(len(inputs))):
            raise ValueError("Неверные индексы эмбеддингов")
        return [row["embedding"] for row in rows]

    def encode(self, inputs):
        try:
            if self.provider == "openai":
                data = self._openai_embeddings(inputs)
            else:
                response = httpx.post(self.url + "/api/embed",
                                      json={"model": self.model, "input": inputs, "truncate": False},
                                      timeout=httpx.Timeout(120, connect=5), trust_env=not local_server(self.url))
                response.raise_for_status()
                data = response.json()["embeddings"]
            vectors = np.asarray(data, dtype="<f4")
            if vectors.ndim != 2 or vectors.shape[0] != len(inputs) or not vectors.shape[1]:
                raise ValueError("Размер матрицы эмбеддингов")
            lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
            if not np.all(np.isfinite(lengths) & (lengths > 0)):
                raise ValueError("Недопустимый вектор")
            return vectors / lengths
        except httpx.HTTPStatusError as exc:
            raise IndexUnavailable(f"Сервер эмбеддингов вернул HTTP {exc.response.status_code}.") from exc
        except (httpx.HTTPError, httpx.InvalidURL, KeyError, TypeError, ValueError, OverflowError) as exc:
            raise IndexUnavailable(f"Не удалось получить эмбеддинги {self.model} через {self.provider}.") from exc


def chunks(clauses):
    for clause in clauses:
        text = clause["text"]
        start = 0
        while start < len(text):
            ordinary = not clause["id"].startswith("app") and len(text) <= 6000
            end = len(text) if ordinary else min(start + CHUNK, len(text))
            if end < len(text):
                split = text.rfind("\n", start + CHUNK // 2, end)
                if split < 0:
                    split = text.rfind(" ", start + CHUNK // 2, end)
                if split >= 0:
                    end = split + 1
            section = clause["section"] or ""
            yield (clause["id"], section, clause["start"] + start, clause["start"] + end,
                   section + "\n" + text[start:end])
            if end == len(text):
                break
            start = end - OVERLAP


def index_path(document_id):
    return DB.with_name("rag-demo.sqlite3") if document_id == DEMO_ID else DB


def ensure_index(document_id, clauses=None, embedder=None):
    if not re.fullmatch(r"[a-f0-9]{32}", document_id):
        raise ValueError("Недопустимый идентификатор договора.")
    embedder = embedder or Embedder.configured()
    version = embedder.version()
    key = document_id, embedder.model, version
    with LOCKS[hash(document_id) % len(LOCKS)], closing(sqlite3.connect(index_path(document_id), timeout=30)) as db:
        db.execute(DDL)
        if db.execute("SELECT 1 FROM fragments WHERE document_id=? AND model=? AND version=? LIMIT 1", key).fetchone():
            return key
        if clauses is None:
            path = DEMO_DIR / "contract.txt" if document_id == DEMO_ID else TEXT_DIR / (document_id + ".txt")
            clauses = segment_text(path.read_text(encoding="utf-8"))
        fragments = list(chunks(clauses))
        if not fragments:
            raise IndexUnavailable("В договоре нет текста для поиска.")
        rows = []
        dimension = None
        for i in range(0, len(fragments), 16):
            batch = fragments[i:i + 16]
            vectors = embedder.encode(["passage: " + fragment[-1] for fragment in batch])
            if dimension is not None and vectors.shape[1] != dimension:
                raise IndexUnavailable("Размер векторов изменился при индексации.")
            dimension = vectors.shape[1]
            rows.extend((*key, *frag, vec.astype("<f4", copy=False).tobytes()) for frag, vec in zip(batch, vectors))
        if embedder.version() != version:
            raise IndexUnavailable("Модель эмбеддингов изменилась во время индексации. Повторите запрос.")
        with db:
            db.executemany("INSERT OR IGNORE INTO fragments VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
    return key


def tokens(text):
    return re.findall(r"\d+(?:[.,]\d+)*|[^\W\d_]+", text.casefold().replace("ё", "е"))


@lru_cache(maxsize=8)
def load_index(db_path, key):
    with closing(sqlite3.connect(db_path)) as db:
        rows = db.execute("""SELECT clause_id, section, start, end, search_text, vector FROM fragments
                             WHERE document_id=? AND model=? AND version=? ORDER BY start""", key).fetchall()
    corpus = [tokens(row[4]) or [""] for row in rows]
    return [row[:5] for row in rows], BM25Okapi(corpus), np.stack([np.frombuffer(row[5], dtype="<f4") for row in rows])


def retrieve(document_id: str, question: str, *, clauses: list[Clause] | None = None, limit=6):
    embedder = Embedder.configured()
    key = ensure_index(document_id, clauses, embedder)
    fragments, bm25, matrix = load_index(index_path(document_id), key)
    words = tokens(question)
    depth = min(3 * limit, len(fragments))

    def lexical():
        scores = bm25.get_scores(words)
        # В маленьком корпусе IDF может быть нулевым или отрицательным.
        matches = [i for i, frequencies in enumerate(bm25.doc_freqs) if any(w in frequencies for w in words)]
        return sorted(matches, key=lambda i: scores[i], reverse=True)[:depth]

    with ThreadPoolExecutor(max_workers=1) as pool:
        lexical_ranking = pool.submit(lexical)
        vector = embedder.encode(["query: " + question])[0]
        if len(vector) != matrix.shape[1] or embedder.version() != key[2]:
            raise IndexUnavailable("Версия или размер векторов изменились. Повторите запрос.")
        semantic = np.argsort(-(matrix @ vector), kind="stable")[:depth]
        rankings = [lexical_ranking.result(), semantic]
    fused = {}
    for ranking in rankings:
        for rank, i in enumerate(ranking, 1):
            fused[i] = fused.get(i, 0) + 1 / (60 + rank)
    result = []
    for i in sorted(fused, key=fused.get, reverse=True)[:limit]:
        clause_id, section, start, end, search_text = fragments[i]
        result.append(dict(clause_id=clause_id, section=section, start=start, end=end, text=search_text[len(section) + 1:]))
    return result
