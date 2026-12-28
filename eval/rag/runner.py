"""Оценка чата на размеченных вопросах. Запуск из корня: python -m eval.rag"""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from time import monotonic

from backend.common.segment import segment_text
from backend.rag import document_chat, retrieval

from ..common import GOLD, RESULTS, ROOT, load_document, select_documents
from ..common.io_utils import load, save

CLASSIC_VERSION = 3


def generate(job):
    path, q, clauses, key, offsets = job
    row = load(path)
    started = monotonic()
    trace = []
    diagnostics = {}
    try:
        req = document_chat.ChatRequest(question=q["question"], history=q["history"])
        row["answer"] = document_chat.ask(key, req, clauses, trace=trace, diagnostics=diagnostics,
                                          table_offsets=offsets)
        row.pop("error", None)
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {str(exc)[:350]}"
    row.update(context=trace, diagnostics=diagnostics, seconds=round(monotonic()-started, 2))
    save(path, row)
    return row


def run_batch(jobs, workers, folder):
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = iter(jobs)
        active = set()
        for n in range(1, len(jobs)+1):
            while len(active) < workers and not (folder / "STOP").exists():
                job = next(pending, None)
                if job is None:
                    break
                active.add(pool.submit(generate, job))
            if not active:
                return
            done = next(as_completed(active))
            active.remove(done)
            row = done.result()
            print(f"{n}/{len(jobs)}", row["id"], row["seconds"], row.get("error") or
                  f'{len(row["answer"]["parts"])} частей', flush=True)


def collect(folder, docs, source_dir, workers, retrieval_only):
    jobs = []
    for doc in docs:
        extracted = load_document(doc, source_dir)
        clauses = segment_text(extracted.text)
        key = doc["text_sha256"][:32]
        for q in doc["chat"]:
            if (folder / "STOP").exists():
                return
            path = folder / (q["id"] + ".json")
            row = load(path)
            if not row:
                hits = retrieval.retrieve(key, q["question"], clauses=clauses)
                spans = [{k: h[k] for k in ("clause_id", "start", "end")} for h in hits]
                row = dict(id=q["id"], top10=spans, top6=spans[:6])
                save(path, row)
            if "answer" not in row:
                jobs.append((path, q, clauses, key, extracted.table_offsets))
        print(doc["id"], "поиск завершён", flush=True)
    if not retrieval_only:
        run_batch(jobs, workers, folder)


def new_folder():
    return RESULTS / datetime.now().strftime("rag_%Y%m%d_%H%M%S_%f")


def copy_for_rejudge(source, docs, config):
    """Снимок завершённой генерации. Старые оценки, STOP и индекс остаются в исходной папке."""
    meta = load(source / "run.json")
    if any(meta.get(k) != v for k, v in config.items()):
        raise ValueError("Для повторной оценки нужны исходные договоры и версия разметки")
    rows = {}
    for doc in docs:
        for q in doc["chat"]:
            filename = q["id"] + ".json"
            row = load(source / filename)
            if (row.get("id") != q["id"] or "top6" not in row or "context" not in row
                    or ("answer" not in row and "error" not in row)):
                raise ValueError(f"Генерация не завершена для {q['id']}")
            row.pop("judge", None)
            row.pop("judge_error", None)
            rows[filename] = row
    meta.pop("judge", None)
    meta.pop("judge_version", None)
    folder = new_folder()
    folder.mkdir(parents=True)
    for filename, row in rows.items():
        save(folder / filename, row)
    save(folder / "run.json", dict(meta, rejudged_from=str(source.resolve())))
    return folder


def main():
    parser = argparse.ArgumentParser(prog="python -m eval.rag", description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--docs", nargs="+", type=str.upper)
    selection.add_argument("-n", "--limit", type=int)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--retrieval-only", action="store_true")
    mode.add_argument("--skip-judge", action="store_true")
    mode.add_argument("--report-only", action="store_true")
    mode.add_argument("--judge-only", action="store_true")
    mode.add_argument("--rejudge", action="store_true",
                      help="Переоценить все ответы из --resume в новой папке без генерации")
    args = parser.parse_args()
    saved_only = args.judge_only or args.report_only or args.rejudge
    if args.workers < 1 or (saved_only and not args.resume):
        parser.error("Нужны --workers >= 1 и --resume для готовых данных")
    gold = json.loads(GOLD.read_bytes())
    folder = args.resume or new_folder()
    meta_path = folder / "run.json"
    if args.resume and not meta_path.is_file():
        parser.error("Нет run.json")
    meta = load(meta_path)
    try:
        ids = args.docs or (meta.get("docs") if args.limit is None else None)
        docs = select_documents(gold["documents"], args.limit, ids)
    except ValueError as exc:
        parser.error(str(exc))
    config = dict(gold=hashlib.sha256(GOLD.read_bytes()).hexdigest(), docs=[d["id"] for d in docs])
    if not saved_only:
        if args.resume and (meta.get("retrieval") != "dense" or meta.get("top_k") != retrieval.TOP_K):
            parser.error("В папке другой вариант поиска. Для Dense Top-10 запустите новый прогон без --resume.")
        config.update(retrieval="dense", top_k=retrieval.TOP_K)
        if not args.retrieval_only:
            if "model" in meta and meta.get("classic_version") != CLASSIC_VERSION:
                parser.error("Изменилась генерация Classic. Для новых ответов запустите прогон без --resume")
            config["table_tool"] = 1
            config["classic_version"] = CLASSIC_VERSION
        e = retrieval.Embedder.configured()
        config.update(embedder=e.model, version=e.version())
        if not args.retrieval_only:
            config["model"] = document_chat.get_model().model_name
            config["generation"] = "classic"
    if any(k in meta and meta[k] != v for k, v in config.items()):
        parser.error("Изменились условия прогона")
    if args.rejudge:
        try:
            folder = copy_for_rejudge(folder, docs, config)
        except ValueError as exc:
            parser.error(str(exc))
    elif not saved_only:
        folder.mkdir(exist_ok=True, parents=True)
        save(meta_path, {**meta, **config})
    print(folder, flush=True)
    if not args.report_only:
        if not saved_only:
            original = retrieval.DB
            try:
                retrieval.DB = folder / "index.sqlite3"
                collect(folder, docs, ROOT / gold["source_dir"], args.workers, args.retrieval_only)
            finally:
                retrieval.DB = original
        if not args.retrieval_only and not args.skip_judge and not (folder / "STOP").exists():
            from .judge import judge
            judge(folder, docs, args.workers)
    from .metrics import report
    report(folder, docs)
