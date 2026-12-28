"""Сравнение BM25, векторного и гибридного поиска без генерации ответов."""
import argparse
import hashlib
import json
import math
import re
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
from rank_bm25 import BM25Okapi

from backend.common.segment import segment_text
from backend.rag import retrieval

from ..common import GOLD, RESULTS, ROOT, load_document, select_documents
from ..common.io_utils import load, save
from .metrics import matched
from .reranker import MAX_LENGTH, MODEL, REVISION, Reranker

METHODS = ("bm25", "dense", "hybrid")
WEIGHTS = {"rrf80": 0.8, "rrf90": 0.9}
EXTENDED_METHODS = (*METHODS, *WEIGHTS, "dense_rerank", "hybrid_rerank")
COMPARISONS = [(name, "dense") for name in EXTENDED_METHODS[2:]] + [("hybrid_rerank", "hybrid")]
CUTOFFS = (1, 3, 6, 10)
# Сохраняем глубину исходного гибридного поиска для сравнения с прежними прогонами.
DEPTH = 18
RRF_K = 60


def tokens(text):
    return re.findall(r"\d+(?:[.,]\d+)*|[^\W\d_]+", text.casefold().replace("ё", "е"))


def lexical_index(fragments):
    return BM25Okapi([tokens(fragment[4]) or [""] for fragment in fragments])


def lexical_search(bm25, question):
    start = perf_counter()
    words = tokens(question)
    scores = bm25.get_scores(words)
    # Учитываем даже совпадения с нулевым или отрицательным IDF.
    matches = [i for i, freq in enumerate(bm25.doc_freqs) if any(w in freq for w in words)]
    ranking = sorted(matches, key=lambda i: scores[i], reverse=True)[:DEPTH]
    return ranking, (perf_counter() - start) * 1000


def rrf(lexical, dense, dense_weight=0.5):
    fused = {}
    for ranking, weight in ((lexical, 1 - dense_weight), (dense, dense_weight)):
        for rank, i in enumerate(ranking, 1):
            fused[i] = fused.get(i, 0) + weight / (RRF_K + rank)
    return sorted(fused, key=fused.get, reverse=True)


def search(question, bm25, matrix, embedder, *, fragments=None, reranker=None):
    """По одному запуску BM25 и dense. Время каждого метода учитывает только его этапы."""
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(lexical_search, bm25, question)
        dense_start = perf_counter()
        dense = retrieval.dense_search(question, matrix, embedder, limit=DEPTH)
        dense_ms = (perf_counter() - dense_start) * 1000
        lexical, lexical_ms = future.result()
    parallel_ms = (perf_counter() - start) * 1000
    results = {"bm25": (lexical, lexical_ms), "dense": (dense, dense_ms)}
    weights = {"hybrid": 0.5}
    if reranker is not None:
        weights.update(WEIGHTS)
    for name, weight in weights.items():
        start = perf_counter()
        ranking = rrf(lexical, dense, weight)
        results[name] = (ranking, parallel_ms + (perf_counter() - start) * 1000)
    if reranker is not None:
        # Отдельные вызовы позволяют измерить задержку каждой схемы независимо.
        for source in ("dense", "hybrid"):
            ranking, base_ms = results[source]
            start = perf_counter()
            reranked = reranker.rank(question, fragments, ranking[:DEPTH])
            results[source + "_rerank"] = (reranked, base_ms + (perf_counter() - start) * 1000)
    return results


def evaluate(question, evidence, fragments, results):
    facts = [c for c in question["required_claims"] if any(c["evidence_sets"])]
    keys = {key for fact in facts for group in fact["evidence_sets"] for key in group}
    refs = [evidence[key] for key in keys]
    # Для ранга учитываем пересечение с любым источником. Для Recall нужны
    # полные наборы цитат, включая цитаты на стыках фрагментов, как в eval.rag.
    relevant = {i for i, (cid, _, start, end, _) in enumerate(fragments)
                if any(cid == ref["clause_id"] and start < ref["end"] and end > ref["start"]
                       for ref in refs)}
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(6, len(relevant)) + 1))
    row = dict(id=question["id"], searchable=len(facts))
    for method, (ranking, ms) in results.items():
        top = ranking[:max(CUTOFFS)]
        hits = [dict(clause_id=fragments[i][0], start=fragments[i][2], end=fragments[i][3]) for i in top]
        ranks = [rank for rank, i in enumerate(top, 1) if i in relevant]
        dcg = sum(1 / math.log2(rank + 1) for rank in ranks if rank <= 6)
        found = {str(k): [c["id"] for c in facts if matched(c, evidence, hits[:k])] for k in CUTOFFS}
        row[method] = dict(hits=hits, found=found, ms=ms, relevant_ranks=ranks,
                           rr_at_10=1 / ranks[0] if ranks else 0, ndcg_at_6=dcg / ideal if ideal else 0)
    for name, baseline in COMPARISONS:
        if name in results:
            before = set(row[baseline]["found"]["6"])
            after = set(row[name]["found"]["6"])
            row[f"{name}_vs_{baseline}"] = dict(gained=sorted(after - before), lost=sorted(before - after))
    return row


def summarize(rows, methods=METHODS):
    scored = [row for row in rows if row["searchable"]]
    questions = len(scored)
    facts = sum(row["searchable"] for row in scored)
    summary = dict(questions=len(rows), searchable_questions=questions, searchable_facts=facts)
    for method in methods:
        found = {k: sum(len(row[method]["found"][str(k)]) for row in scored) for k in CUTOFFS}
        full = sum(len(row[method]["found"]["6"]) == row["searchable"] for row in scored)
        times = [row[method]["ms"] for row in rows]
        metrics = {f"Recall@{k}": n / facts if facts else None for k, n in found.items()}
        metrics["Full Coverage@6"] = full / questions if questions else None
        for metric, key in [("MRR@10", "rr_at_10"), ("nDCG@6", "ndcg_at_6")]:
            metrics[metric] = sum(row[method][key] for row in scored) / questions if questions else None
        for p in (50, 95):
            metrics[f"p{p}_ms"] = float(np.percentile(times, p)) if times else None
        summary[method] = dict(metrics=metrics, found_at_6=found[6], full_at_6=full)
    for name, baseline in COMPARISONS:
        if name not in methods:
            continue
        key = f"{name}_vs_{baseline}"
        gained = sum(len(row[key]["gained"]) for row in scored)
        lost = sum(len(row[key]["lost"]) for row in scored)
        summary[key] = dict(gained=gained, lost=lost,
                            recall_at_6_delta_pp=100 * (gained - lost) / facts if facts else None)
    return summary


def copy_index(folder, config):
    """Копируем индекс совместимого завершённого прогона, не меняя исходные файлы."""
    for source in sorted(RESULTS.glob("ablation_*"), reverse=True):
        if not (source / "summary.json").is_file() or not (source / "index.sqlite3").is_file():
            continue
        meta = load(source / "run.json")
        if (any(meta.get(k) != config[k] for k in ("gold", "embedder", "version"))
                or not set(config["docs"]).issubset(meta.get("docs", []))):
            continue
        for filename in ("index.sqlite3", "rag-demo.sqlite3"):
            path = source / filename
            if path.is_file():
                with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db, \
                        closing(sqlite3.connect(folder / filename)) as target:
                    db.backup(target)
        return source.name
    return None


def collect(folder, docs, source_dir, embedder, version, reranker=None):
    methods = EXTENDED_METHODS if reranker is not None else METHODS
    rows = []
    by_document = {}
    for n, doc in enumerate(docs, 1):
        extracted = load_document(doc, source_dir)
        document_id = doc["text_sha256"][:32]
        clauses = segment_text(extracted.text)
        key = retrieval.ensure_index(document_id, clauses, embedder)
        if key[2] != version:
            raise retrieval.IndexUnavailable("Модель эмбеддингов изменилась между договорами.")
        fragments, matrix = retrieval.load_index(retrieval.index_path(document_id), key)
        bm25 = lexical_index(fragments)
        if reranker is not None and fragments != list(retrieval.chunks(clauses)):
            raise ValueError("Разбиение на фрагменты изменилось. Повторите с --fresh-index.")
        batch = []
        for q in doc["chat"]:
            results = search(q["question"], bm25, matrix, embedder, fragments=fragments, reranker=reranker)
            if embedder.version() != version:
                raise retrieval.IndexUnavailable("Модель эмбеддингов изменилась во время поиска.")
            batch.append(evaluate(q, doc["evidence"], fragments, results))
        save(folder / (doc["id"] + ".json"), batch)
        by_document[doc["id"]] = summarize(batch, methods)
        rows.extend(batch)
        print(f'{n}/{len(docs)} {doc["id"]} · вопросов {len(batch)}', flush=True)
    return dict(**summarize(rows, methods), by_document=by_document)


def print_report(summary):
    print(f'Вопросов с источниками {summary["searchable_questions"]}/{summary["questions"]}, '
          f'фактов с источниками {summary["searchable_facts"]}')
    methods = [name for name in EXTENDED_METHODS if name in summary]
    widths = [max(10, len(name)) for name in methods]
    print(f'{"Метрика":<18}', *(name.rjust(w) for name, w in zip(methods, widths)))
    for metric in summary["bm25"]["metrics"]:
        fmt = ".2f" if metric.endswith("_ms") else ".2%"
        values = [summary[name]["metrics"][metric] for name in methods]
        print(f"{metric:<18}", *((format(v, fmt) if v is not None else "—").rjust(w)
                                 for v, w in zip(values, widths)))
    for name, baseline in COMPARISONS:
        delta = summary.get(f"{name}_vs_{baseline}")
        if delta and delta["recall_at_6_delta_pp"] is not None:
            print(f'{name} против {baseline} в топ-6 · добавлено фактов {delta["gained"]}, '
                  f'потеряно {delta["lost"]}, изменение Recall@6 {delta["recall_at_6_delta_pp"]:+.2f} п.п.')


def main():
    parser = argparse.ArgumentParser(prog="python -m eval.rag.ablation", description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--docs", nargs="+", type=str.upper, help="Договоры по ID, например D01 D04")
    selection.add_argument("-n", "--limit", type=int, help="Первые N договоров, по умолчанию все")
    parser.add_argument("--extended", action="store_true", help="Добавить E3–E6 с весами RRF и реранкером")
    parser.add_argument("--reranker-path", type=Path, help="Папка локального реранкера без скачивания с Hugging Face")
    parser.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto",
                        help="Устройство для реранкера, по умолчанию выбирается автоматически")
    parser.add_argument("--batch-size", type=int, default=8, help="Число пар за вызов реранкера")
    parser.add_argument("--fresh-index", action="store_true", help="Построить индекс заново при --extended")
    args = parser.parse_args()
    if args.reranker_path is not None:
        if not args.extended:
            parser.error("--reranker-path используется вместе с --extended")
        args.reranker_path = args.reranker_path.expanduser().resolve()
    if args.batch_size < 1:
        parser.error("--batch-size должен быть положительным")
    raw = GOLD.read_bytes()
    gold = json.loads(raw)
    try:
        docs = select_documents(gold["documents"], args.limit, args.docs)
        embedder = retrieval.Embedder.configured()
        version = embedder.version()
        reranker = Reranker(args.device, args.batch_size, args.reranker_path) if args.extended else None
        folder = RESULTS / datetime.now().strftime("ablation_%Y%m%d_%H%M%S_%f")
        folder.mkdir(parents=True)
        config = dict(gold=hashlib.sha256(raw).hexdigest(), docs=[d["id"] for d in docs],
                      embedder=embedder.model, version=version, cutoffs=CUTOFFS, depth=DEPTH, rrf_k=RRF_K)
        if reranker is not None:
            config.update(dense_weights=WEIGHTS, reranker=str(args.reranker_path or MODEL),
                          reranker_revision=None if args.reranker_path else REVISION,
                          device=reranker.device, batch_size=args.batch_size, max_length=MAX_LENGTH,
                          rerank_depth=DEPTH)
            if not args.fresh_index:
                config["index_from"] = copy_index(folder, config)
                if config["index_from"]:
                    print("Копия индекса из", config["index_from"], flush=True)
        save(folder / "run.json", config)
        print(folder, embedder.model, flush=True)
        original = retrieval.DB
        try:
            retrieval.DB = folder / "index.sqlite3"
            summary = collect(folder, docs, ROOT / gold["source_dir"], embedder, version, reranker)
        finally:
            retrieval.DB = original
    except (ValueError, retrieval.IndexUnavailable, FileNotFoundError) as exc:
        parser.error(str(exc))
    save(folder / "summary.json", summary)
    print_report(summary)


if __name__ == "__main__":
    main()
