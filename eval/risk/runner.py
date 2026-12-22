"""Проверка трёх типов рисков. Из корня проекта: .venv/bin/python -m eval.risks --limit 2"""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from time import monotonic

from backend.common.segment import segment_text
from backend.risk import risk_agent, risk_conditions

from ..common import GOLD, RESULTS, ROOT, load_document, select_documents
from ..common.io_utils import load, save
from .metrics import report


def select_regimes(docs, overrides, saved):
    regimes = {d["id"]: d["procurement_regime"] for d in docs}
    for pair in overrides:
        key, _, law = pair.upper().partition("=")
        law = law.removesuffix("-ФЗ")
        if key not in regimes or law not in ("44", "223"):
            raise ValueError(f"Укажите ID выбранного договора и 44 или 223 в --regime, получено {pair}")
        if regimes[key] and regimes[key] != law + "-ФЗ":
            raise ValueError(f"{key}: уже указан режим {regimes[key]}")
        regimes[key] = law + "-ФЗ"
    for key, law in saved.items():
        if law and regimes[key] and law != regimes[key]:
            raise ValueError(f"{key}: в сохранённом прогоне другой режим закупки")
        regimes[key] = law or regimes[key]
    return regimes


def prepare(docs, source_dir):
    norms = {row["norm_id"]: row for row in risk_agent.query_norms(
        "SELECT norm_id, version_id, norm_text, snapshot_date, edition_date FROM legal_norms", ())}
    versions = {n["version_id"] for n in norms.values()}
    texts = {}
    for doc in docs:
        key = doc["id"]
        text = load_document(doc, source_dir).text
        texts[key] = text
        clauses = {c["id"]: c for c in segment_text(text)}
        kinds = [r["risk_type"] for r in doc["risks"]]
        if len(kinds) != len(set(kinds)) or set(kinds) != risk_agent.RISK_TASKS.keys():
            raise ValueError(f"{key}: типы рисков агента и разметки различаются")
        for risk in doc["risks"]:
            if not any(risk["evidence_sets"]) or not any(risk["norm_sets"]):
                raise ValueError(f"{risk['id']}: нет эталонных источников")
            for group in risk["evidence_sets"]:
                for ref in group:
                    e = doc["evidence"][ref]
                    c = clauses.get(e["clause_id"])
                    if (not c or not c["start"] <= e["start"] < e["end"] <= c["end"]
                            or text[e["start"]:e["end"]] != e["quote"]):
                        raise ValueError(f"{risk['id']}: изменился фрагмент {ref}")
            if any(set(group) - versions for group in risk["norm_sets"]):
                raise ValueError(f"{risk['id']}: версия нормы отсутствует в SQLite")
    return texts, norms


def run_document(folder, key, regime, text):
    if (folder / "STOP").exists():
        return
    started = monotonic()
    row = dict(id=key, procurement_regime=regime)
    print(key, regime, "· начало", flush=True)
    try:
        # Как в приложении до извлечения карточки. Агент сам уточняет вид договора.
        row["checks"] = risk_agent.check_risks(segment_text(text), regime)
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {str(exc)[:350]}"
    row["seconds"] = round(monotonic() - started, 2)
    save(folder / f"{key}.json", row)
    statuses = [c.get("issue_kind") or c["status"] for c in row.get("checks", [])]
    print(key, f"{row['seconds']} с ·", row.get("error") or ", ".join(statuses), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m eval.risks", description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--docs", nargs="+", type=str.upper, help="Договоры по ID")
    selection.add_argument("-n", "--limit", type=int, help="Первые N договоров из разметки")
    parser.add_argument("--workers", type=int, default=1, help="Число договоров одновременно")
    parser.add_argument("--regime", action="append", default=[], metavar="ID=44|223",
                        help="Указать отсутствующий режим закупки. Флаг можно повторить")
    parser.add_argument("--resume", type=Path, help="Папка прогона для продолжения")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--report-only", action="store_true", help="Пересчитать отчёт без модели")
    mode.add_argument("--dry-run", action="store_true", help="Проверить исходники и разметку без модели")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("Нужен --workers >= 1")
    if args.report_only and (not args.resume or args.regime):
        parser.error("Для --report-only укажите --resume без изменения режима закупки")

    gold_bytes = GOLD.read_bytes()
    gold = json.loads(gold_bytes)
    folder = args.resume or RESULTS / datetime.now().strftime("risks_%Y%m%d_%H%M%S_%f")
    meta = load(folder / "run.json")
    if args.resume and meta.get("task") != "risks":
        parser.error("В папке --resume нет прогона оценки рисков")
    try:
        ids = args.docs or (meta.get("docs") if args.limit is None else None)
        docs = select_documents(gold["documents"], args.limit, ids)
        config = dict(task="risks", docs=[d["id"] for d in docs],
                      gold=hashlib.sha256(gold_bytes).hexdigest(), gold_status=gold["status"],
                      norms=hashlib.sha256(risk_agent.NORMS_DB.read_bytes()).hexdigest())
        if meta and any(meta[k] != v for k, v in config.items()):
            parser.error("Изменились договоры, разметка или база норм")
        regimes = select_regimes(docs, args.regime, meta.get("regimes", {}))
        texts, norms = prepare(docs, ROOT / gold["source_dir"])
    except (ValueError, OSError) as exc:
        parser.error(str(exc))

    statuses = {d["id"]: d["regime_status"] for d in docs}
    for key, law in regimes.items():
        if not law:
            print(f"{key} · пропуск, режим закупки неизвестен. Для включения укажите --regime {key}=44 или {key}=223")
        elif statuses[key] != "explicit":
            origin = "предположительно" if statuses[key] == "inferred" else "задан вручную"
            print(f"{key} · {law} ({origin})")
    if args.dry_run:
        print(f"Исходники и эталоны проверены для {len(docs)} договоров. Доступно проверок",
              sum(len(d["risks"]) for d in docs if regimes[d["id"]]), "из", sum(len(d["risks"]) for d in docs))
        return

    print(folder, flush=True)
    if not args.report_only:
        jobs = [key for key, law in regimes.items() if law and "checks" not in load(folder / f"{key}.json")]
        if jobs:
            try:
                model = risk_agent.get_model()
            except ValueError as exc:
                parser.error(str(exc))
            config.update(model=model.model_name, temperature=model.temperature,
                          agent=hashlib.sha256(Path(risk_agent.__file__).read_bytes()).hexdigest(),
                          conditions=hashlib.sha256(Path(risk_conditions.__file__).read_bytes()).hexdigest())
            if any(k in meta and meta[k] != value for k, value in config.items()):
                parser.error("Изменилась модель или код агента. Начните новый прогон")
        folder.mkdir(exist_ok=True, parents=True)
        save(folder / "run.json", {**meta, **config, "regimes": regimes, "regime_status": statuses})
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(run_document, folder, key, regimes[key], texts[key]) for key in jobs]
            for future in futures:
                future.result()
    return report(folder, docs, regimes, texts, norms)
