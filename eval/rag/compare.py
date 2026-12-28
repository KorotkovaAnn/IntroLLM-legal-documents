"""Сравнение качества ответов чата с тремя вариантами векторного поиска."""
import argparse
import hashlib
import json
from datetime import datetime
from functools import lru_cache, partial
from itertools import combinations
from pathlib import Path
from threading import Lock
from unittest.mock import patch

from backend.common.segment import segment_text
from backend.rag import document_chat, retrieval

from ..common import GOLD, RESULTS, ROOT, load_document, model_settings, select_documents
from ..common.io_utils import load, save
from . import judge, metrics, runner
from .ablation import DEPTH, copy_index
from .reranker import MAX_LENGTH, MODEL, REVISION, Reranker

VARIANTS = {"dense_6": 6, "dense_10": 10, "rerank_6": 6}
QUALITY = ("Полнота фактов в ответе", "Корректность ответа", "Подтверждённость частей",
           "Верно и подтверждено", "Покрытие контекста")


def prepare(folder, docs, source_dir, embedder, version):
    documents = {}
    indexes = {}
    with patch.object(retrieval, "DB", folder / "index.sqlite3"):
        for doc in docs:
            extracted = load_document(doc, source_dir)
            clauses = segment_text(extracted.text)
            key = doc["text_sha256"][:32]
            index = retrieval.ensure_index(key, clauses, embedder)
            if index[2] != version:
                raise retrieval.IndexUnavailable("Модель эмбеддингов изменилась во время сравнения.")
            fragments, matrix = retrieval.load_index(retrieval.index_path(key), index)
            if fragments != list(retrieval.chunks(clauses)):
                raise ValueError(f'Индекс не соответствует тексту {doc["id"]}. Запустите с --fresh-index.')
            indexes[key] = fragments, matrix
            documents[key] = clauses, extracted.table_offsets
    return documents, indexes


def make_search(indexes, embedder, version, reranker):
    # Кэшируем только ранги фрагментов в пределах одного запуска. Контекст,
    # ответы, история и оценки Judge не переносятся между вариантами.
    lock = Lock()

    @lru_cache(maxsize=2048)
    def dense(key, query):
        ranking = retrieval.dense_search(query, indexes[key][1], embedder, limit=DEPTH)
        if embedder.version() != version:
            raise retrieval.IndexUnavailable("При поиске изменилась модель эмбеддингов.")
        return ranking

    @lru_cache(maxsize=2048)
    def rerank(key, query):
        candidates = dense(key, query)
        with lock:
            return reranker.rank(query, indexes[key][0], candidates)

    def search(document_id, question, *, clauses=None, variant):
        rank = rerank if variant == "rerank_6" else dense
        fragments = indexes[document_id][0]
        return retrieval.ranked_hits(fragments, rank(document_id, question)[:VARIANTS[variant]])

    return search


def generate(folder, docs, documents, search, workers):
    jobs = []
    for n, doc in enumerate(docs, 1):
        key = doc["text_sha256"][:32]
        clauses, offsets = documents[key]
        for q in doc["chat"]:
            path = folder / (q["id"] + ".json")
            row = load(path)
            if not row:
                hits = search(key, q["question"], clauses=clauses)
                spans = [{k: h[k] for k in ("clause_id", "start", "end")} for h in hits]
                # Для стандартного Recall@6 всегда берём ровно срез до шести.
                save(path, dict(id=q["id"], top6=spans[:6], initial_hits=spans))
            if "answer" not in row:
                jobs.append((path, q, clauses, key, offsets))
        print(f'{n}/{len(docs)} {doc["id"]} · исходная выдача готова', flush=True)
    # Варианты выполняются последовательно в отдельном CLI-процессе. Все
    # потоки чата, в том числе инструменты агента, используют один поиск.
    with patch.object(document_chat, "retrieve", search):
        runner.run_batch(jobs, workers, folder)


def compare(folder, reports):
    results = {}
    complete = True
    for name, report in reports.items():
        counts = report["totals"]
        if counts["evaluated"] != counts["questions"] or counts["errors"] or counts["judge_errors"]:
            complete = False
        results[name] = dict(totals=counts, metrics={key: report["metrics"][key] for key in QUALITY})
    summary = dict(complete=complete, variants=results, comparisons={})
    if complete:
        print(f'{"Метрика":<27}', *(f"{name:>19}" for name in VARIANTS))
        for key in QUALITY:
            print(f"{key:<27}", *(results[name]["metrics"][key].rjust(19) for name in VARIANTS))
        for left, right in combinations(VARIANTS, 2):
            delta = {}
            for metric in ("correct", "grounded"):
                before = {q for q, info in reports[left]["questions"].items() if info[metric]}
                after = {q for q, info in reports[right]["questions"].items() if info[metric]}
                delta[metric] = dict(gained=sorted(after - before), lost=sorted(before - after))
            summary["comparisons"][f"{right}_vs_{left}"] = delta
            print(f'{right} против {left} · верных ответов добавилось {len(delta["correct"]["gained"])}, '
                  f'потеряно {len(delta["correct"]["lost"])}')
    else:
        print("Есть незавершённые проверки или ошибки. Для продолжения укажите --resume", folder)
    save(folder / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(prog="python -m eval.rag.compare", description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--limit", type=int, default=8, help="Первые N договоров, по умолчанию 8")
    selection.add_argument("--resume", type=Path, help="Папка сравнения для продолжения")
    parser.add_argument("--workers", type=int, default=1, help="Параллельные вопросы внутри варианта")
    parser.add_argument("--reranker-path", type=Path, help="Локальная папка реранкера")
    parser.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"))
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--fresh-index", action="store_true", help="Не копировать индекс прошлого прогона")
    args = parser.parse_args()
    if args.workers < 1 or (args.batch_size is not None and args.batch_size < 1):
        parser.error("--workers и --batch-size должны быть положительными")
    if args.resume and args.fresh_index:
        parser.error("--fresh-index доступен только для нового сравнения")
    folder = args.resume or RESULTS / datetime.now().strftime("chat_compare_%Y%m%d_%H%M%S_%f")
    meta = load(folder / "run.json")
    if args.resume and meta.get("kind") != "chat_compare":
        parser.error("Укажите папку прогона eval.rag.compare")
    raw = GOLD.read_bytes()
    gold = json.loads(raw)
    try:
        docs = select_documents(gold["documents"], args.limit, meta.get("docs"))
        embedder = retrieval.Embedder.configured()
        version = embedder.version()
        local = args.reranker_path or meta.get("reranker_path")
        path = Path(local).expanduser().resolve() if local else None
        batch = args.batch_size or meta.get("batch_size", 8)
        config = dict(kind="chat_compare", gold=hashlib.sha256(raw).hexdigest(), docs=[d["id"] for d in docs],
                      variants=VARIANTS, depth=DEPTH, classic_version=runner.CLASSIC_VERSION,
                      embedder=embedder.model, version=version, model=document_chat.get_model().model_name,
                      judge=model_settings()[1], judge_version=judge.JUDGE_VERSION, batch_size=batch,
                      device=args.device or meta.get("device", "auto"), max_length=MAX_LENGTH,
                      reranker_path=str(path) if path else None, reranker=path.name if path else MODEL,
                      reranker_revision=None if path else REVISION)
        if args.resume and any(meta.get(k) != v for k, v in config.items()):
            parser.error("Изменились модели, параметры или разметка. Начните новое сравнение.")
        if not args.resume:
            folder.mkdir(parents=True)
            if not args.fresh_index:
                config["index_from"] = copy_index(folder, config)
            save(folder / "run.json", config)
        print(folder, flush=True)
        print(f'Вопросов на вариант {sum(len(doc["chat"]) for doc in docs)} · вариантов {len(VARIANTS)}',
              flush=True)
        if config.get("index_from"):
            print("Копия индекса из", config["index_from"], flush=True)
        documents, indexes = prepare(folder, docs, ROOT / gold["source_dir"], embedder, version)
        reranker = Reranker(config["device"], batch, path)
        search = make_search(indexes, embedder, version, reranker)
        reports = {}
        for name in VARIANTS:
            print(f"\n{name} · {len(docs)} договоров", flush=True)
            target = folder / name
            target.mkdir(exist_ok=True)
            if not (target / "run.json").exists():
                save(target / "run.json", dict(config, variant=name))
            generate(target, docs, documents, partial(search, variant=name), args.workers)
            judge.judge(target, docs, args.workers)
            reports[name] = metrics.report(target, docs)
        compare(folder, reports)
        print(folder / "summary.json")
    except (ValueError, retrieval.IndexUnavailable, FileNotFoundError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
