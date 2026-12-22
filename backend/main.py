import json
import re
import sqlite3
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import FastAPI, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.exceptions import OutputParserException
from openai import OpenAIError
from pydantic import ValidationError

from .common import DEMO_DIR, DEMO_ID, ROOT, TEXT_DIR
from .common.parsers import MAX_UPLOAD_BYTES, InputDocumentError, extract_document
from .common.segment import segment_text
from .fields.card_store import read_card, save_card
from .fields.extractor import extract_fields
from .rag.document_chat import ChatRequest, ask
from .rag.retrieval import IndexUnavailable, ensure_index
from .risk.risk_agent import check_risks

FRONTEND = ROOT / "frontend" / "dist"
DEMO_ERROR = "Не удалось открыть пример. Проверьте файлы в data/demo."
ProcurementRegime = Literal["44-ФЗ", "223-ФЗ"]

app = FastAPI(title="Анализатор юридических документов")
app.mount("/static", StaticFiles(directory=FRONTEND, check_dir=False), name="static")


@app.get("/", include_in_schema=False)
def index():
    if not (FRONTEND / "index.html").is_file():
        raise HTTPException(503, "Соберите интерфейс из корня проекта: npm install --prefix frontend && npm run build --prefix frontend")
    return FileResponse(FRONTEND / "index.html")


def document_path(document_id: str) -> Path:
    if document_id == DEMO_ID:
        return DEMO_DIR / "contract.txt"
    if not re.fullmatch(r"[a-f0-9]{32}", document_id):
        raise HTTPException(404, "Договор не найден.")
    return TEXT_DIR / f"{document_id}.txt"


@app.get("/documents/{document_id}/metadata")
def document_metadata(document_id: str):
    path = document_path(document_id)
    if not path.is_file():
        raise HTTPException(404, "Договор не найден.")
    try:
        metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        metadata.pop("table_offsets", None)
        return metadata
    except FileNotFoundError:
        # У документов, загруженных до появления выбора закона, режим неизвестен.
        return {"document_id": document_id, "procurement_regime": None}


def demo_analysis():
    try:
        analysis = json.loads((DEMO_DIR / "analysis.json").read_text(encoding="utf-8"))
        return {"card": analysis["card"], "checks": analysis["checks"]}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise HTTPException(503, DEMO_ERROR) from exc


@app.post("/documents/demo")
def open_demo():
    # Поиск построит индекс при первом вопросе. Для просмотра модели не нужны.
    try:
        text = document_path(DEMO_ID).read_text(encoding="utf-8")
        metadata = document_metadata(DEMO_ID)
    except (OSError, ValueError) as exc:
        raise HTTPException(503, DEMO_ERROR) from exc
    if metadata.get("document_id") != DEMO_ID or metadata.get("procurement_regime") != "44-ФЗ":
        raise HTTPException(503, DEMO_ERROR)
    return {
        **metadata,
        **demo_analysis(),
        "filename": "Пример · Контракт № 727 на поставку лекарств",
        "format": "txt",
        "clauses": segment_text(text),
        "pages_without_text": [],
        "index_notice": "",
    }


@app.post("/documents/{document_id}/fields")
def document_fields(document_id: str):
    try:
        text = document_path(document_id).read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise HTTPException(404, "Договор не найден.") from exc
    try:
        result = extract_fields(segment_text(text), table_offsets=table_offsets(document_id))
        if document_id != DEMO_ID:
            save_card(text, result)
        return result
    except (OutputParserException, ValidationError) as exc:
        raise HTTPException(502, "Ответ модели не соответствует схеме карточки.") from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except OpenAIError as exc:
        raise HTTPException(502, f"Ошибка провайдера ({type(exc).__name__}). Проверьте .env и поддержку json_schema.") from exc


@app.post("/documents/{document_id}/risks")
def document_risks(document_id: str):
    regime = document_metadata(document_id)["procurement_regime"]
    text = document_path(document_id).read_text(encoding="utf-8")
    try:
        card = demo_analysis()["card"] if document_id == DEMO_ID else read_card(text)
        checks = check_risks(segment_text(text), regime, card)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return {"document_id": document_id, "procurement_regime": regime, "checks": checks}


class DocumentQuestion(ChatRequest):
    document_id: str


def table_offsets(document_id):
    metadata = document_path(document_id).with_suffix(".json")
    return json.loads(metadata.read_text(encoding="utf-8")).get("table_offsets", ()) if metadata.is_file() else ()


@app.post("/ask")
def document_question(request: DocumentQuestion):
    try:
        text = document_path(request.document_id).read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise HTTPException(404, "Договор не найден.") from exc
    try:
        return ask(request.document_id, request, segment_text(text),
                   table_offsets=table_offsets(request.document_id))
    except (IndexUnavailable, sqlite3.Error) as exc:
        raise HTTPException(503, str(exc)) from exc
    except (OpenAIError, OutputParserException, ValueError) as exc:
        raise HTTPException(502, f"Не удалось получить ответ модели ({type(exc).__name__}).") from exc


@app.post("/analyze")
def analyze(file: UploadFile, procurement_regime: Annotated[ProcurementRegime, Form()]):
    filename = (file.filename or "").replace("\\", "/").rsplit("/", 1)[-1]
    try:
        fmt, extracted = extract_document(filename, file.file.read(MAX_UPLOAD_BYTES + 1))
    except InputDocumentError as exc:
        raise HTTPException(exc.status_code, str(exc)) from exc

    clauses = segment_text(extracted.text)
    document_id = uuid4().hex
    metadata = {"document_id": document_id, "procurement_regime": procurement_regime}
    text_path = document_path(document_id)
    metadata_path = text_path.with_suffix(".json")
    TEXT_DIR.mkdir(parents=True, exist_ok=True)
    temporary = NamedTemporaryFile(dir=TEXT_DIR, delete=False)
    path = Path(temporary.name)
    try:
        with temporary:
            temporary.write(extracted.text.encode("utf-8"))
        stored = dict(metadata, table_offsets=extracted.table_offsets) if extracted.table_offsets else metadata
        metadata_path.write_text(json.dumps(stored, ensure_ascii=False), encoding="utf-8")
        path.replace(text_path)
    except OSError:
        metadata_path.unlink(missing_ok=True)
        raise
    finally:
        path.unlink(missing_ok=True)

    try:
        ensure_index(document_id, clauses)
        index_notice = ""
    except (IndexUnavailable, sqlite3.Error) as exc:
        index_notice = f"Поисковый индекс пока недоступен. {exc} При поиске попробуем снова."
    return {
        **metadata,
        "filename": filename,
        "format": fmt,
        "clauses": clauses,
        "card": read_card(extracted.text),
        "pages_without_text": extracted.pages_without_text,
        "index_notice": index_notice,
    }
