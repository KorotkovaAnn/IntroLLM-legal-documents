from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
from typing import Literal
from xml.etree import ElementTree
from zipfile import BadZipFile, ZipFile

from docx2python import docx2python, numbering_formats
from docx2python.depth_collector import Par
from lxml.etree import XMLSyntaxError
from pdfminer.pdfdocument import PDFPasswordIncorrect
from pdfminer.psexceptions import PSException
import pdfplumber
from pdfplumber.utils.exceptions import PdfminerException

from .table_cells import legacy_cell_offsets

DocumentFormat = Literal["doc", "docx", "pdf"]
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_DOCX_EXPANDED_BYTES = 100 * 1024 * 1024
MAX_PDF_PAGES = 500
MAX_TEXT_LENGTH = 2_000_000
NUMBER_PLACEHOLDER = re.compile(r"%([1-9])")
IMAGE_PLACEHOLDER = re.compile(r"----[^\n]*\.(?:bmp|emf|gif|jpe?g|png|svg|tiff?|webp|wmf)----", re.IGNORECASE)
NUMBER_FORMATS = {
    "decimal": str,
    "decimalZero": lambda number: f"{number:02d}",
    "lowerLetter": numbering_formats.lower_letter,
    "upperLetter": numbering_formats.upper_letter,
    "lowerRoman": numbering_formats.lower_roman,
    "upperRoman": numbering_formats.upper_roman,
}


class InputDocumentError(ValueError):
    def __init__(self, message: str, status_code: int = 422):
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class ExtractedText:
    text: str
    pages_without_text: tuple[int, ...] = ()
    table_offsets: tuple[tuple[int, ...], ...] = ()


@dataclass(frozen=True)
class WordLevel:
    template: str
    format: str
    start: int


def word_levels(archive: ZipFile) -> dict[str, dict[int, WordLevel]]:
    if "word/numbering.xml" not in archive.namelist():
        return {}

    root = ElementTree.fromstring(archive.read("word/numbering.xml"))
    namespace = root.tag.rpartition("}")[0] + "}"

    def value(element, name, default=None):
        child = element.find(f"{{*}}{name}")
        return child.get(f"{namespace}val", default) if child is not None else default

    def level(element):
        return WordLevel(
            value(element, "lvlText", ""),
            value(element, "numFmt", "decimal"),
            int(value(element, "start", "1")),
        )

    abstracts = {
        element.get(f"{namespace}abstractNumId"): {
            int(item.attrib[f"{namespace}ilvl"]): level(item)
            for item in element.findall("{*}lvl")
        }
        for element in root.findall("{*}abstractNum")
    }
    result = {}
    for element in root.findall("{*}num"):
        levels = abstracts.get(value(element, "abstractNumId"), {}).copy()
        for override in element.findall("{*}lvlOverride"):
            index = int(override.attrib[f"{namespace}ilvl"])
            replacement = override.find("{*}lvl")
            if replacement is not None:
                levels[index] = level(replacement)
            start = value(override, "startOverride")
            if start is not None and index in levels:
                existing = levels[index]
                levels[index] = WordLevel(existing.template, existing.format, int(start))
        result[element.attrib[f"{namespace}numId"]] = levels
    return result


def paragraph_text(paragraph: Par, numbering: dict[str, dict[int, WordLevel]]) -> str:
    runs = paragraph.run_strings
    list_id, positions = paragraph.list_position
    levels = numbering.get(list_id, {}) if positions else {}
    level = levels.get(len(positions) - 1)
    if level and level.format in NUMBER_FORMATS and runs and re.match(r"^\t*\S+\)\t$", runs[0]):
        references = [int(match[1]) - 1 for match in NUMBER_PLACEHOLDER.finditer(level.template)]
        if references and all(
            index < len(positions) and index in levels and levels[index].format in NUMBER_FORMATS
            for index in references
        ):
            values = {
                index: NUMBER_FORMATS[levels[index].format](positions[index] + levels[index].start - 1)
                for index in references
            }
            marker = NUMBER_PLACEHOLDER.sub(lambda match: values[int(match[1]) - 1], level.template)
            runs = [f"{'    ' * (len(positions) - 1)}{marker} ", *runs[1:]]
    return IMAGE_PLACEHOLDER.sub("", "".join(runs))


def is_centered_heading(paragraph: Par) -> bool:
    elem = paragraph.elem
    if elem is None:
        return False
    namespace = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    align = elem.find(f"{namespace}pPr/{namespace}jc")
    if align is None or align.get(namespace + "val") != "center":
        return False
    for run in elem.iter(namespace + "r"):
        if not any(t.text and t.text.strip() for t in run.findall(namespace + "t")):
            continue
        bold = run.find(f"{namespace}rPr/{namespace}b")
        if bold is None or bold.get(namespace + "val") in ("0", "false", "off"):
            return False
    return True


def restore_heading_numbers(blocks: list[str], headings: list[int]) -> None:
    """Восстановить ряд заголовков между первым подпунктом и следующим явным разделом."""
    pending: list[int] = []
    first_number = 0
    for index, stop in zip(headings, [*headings[1:], len(blocks)]):
        title = blocks[index].strip()
        printed = re.match(r"^(\d{1,4})\.\s+\S", title)
        if printed:
            if pending and first_number + len(pending) == int(printed[1]):
                for number, position in enumerate(pending, first_number):
                    blocks[position] = f"{number}. {blocks[position].strip()}"
            pending.clear()
            continue

        if not title[0].isalpha() or title.casefold().startswith("приложение"):
            pending.clear()
            continue

        if not pending:
            # Начало ряда должно подтверждаться пунктом N.1 сразу под заголовком.
            first = blocks[index + 1].lstrip() if index + 1 < stop else ""
            anchor = re.match(r"^(\d{1,4})\.1\.?\s", first)
            if not anchor:
                continue
            first_number = int(anchor[1])

        expected = first_number + len(pending)
        # Любой сохранившийся номер пункта должен относиться к тому же разделу.
        for block in blocks[index + 1:stop]:
            clause = re.match(r"^\s*(\d{1,4})(?:\.\d+)+\.?\s", block)
            if clause and int(clause[1]) != expected:
                pending.clear()
                break
        else:
            pending.append(index)


def extract_docx(payload: bytes, *, converted_doc: bool = False) -> ExtractedText:
    try:
        with ZipFile(BytesIO(payload)) as archive:
            if "[Content_Types].xml" not in archive.namelist() or "_rels/.rels" not in archive.namelist():
                raise InputDocumentError("Не удалось прочитать файл как DOCX.")
            if sum(member.file_size for member in archive.infolist()) > MAX_DOCX_EXPANDED_BYTES:
                raise InputDocumentError("Содержимое DOCX слишком велико после распаковки.", 413)
            numbering = word_levels(archive)

        blocks = []
        headings = []
        with docx2python(BytesIO(payload), duplicate_merged_cells=False) as document:
            for table in document.body_pars:
                if any(par.lineage[1] == "tbl" for row in table for cell in row for par in cell):
                    rows = [
                        [" ".join(" ".join(paragraph_text(par, numbering).split()) for par in cell).strip()
                         for cell in row]
                        for row in table
                    ]
                    if any(any(row) for row in rows):
                        border = "+" + "+".join("---" for _ in rows[0]) + "+"
                        blocks.append("\n".join([border, *(f"| {' | '.join(row)} |" for row in rows), border]))
                else:
                    for par in (par for row in table for cell in row for par in cell):
                        text = paragraph_text(par, numbering)
                        if not text.strip():
                            continue
                        if converted_doc and len(text.strip()) <= 180 and is_centered_heading(par):
                            headings.append(len(blocks))
                        blocks.append(text)
        restore_heading_numbers(blocks, headings)
    except InputDocumentError:
        raise
    except (BadZipFile, ElementTree.ParseError, XMLSyntaxError, KeyError, OSError, ValueError, RuntimeError) as exc:
        raise InputDocumentError("Не удалось прочитать файл как DOCX. Проверьте, что документ открывается.") from exc

    return ExtractedText("\n\n".join(blocks))


def extract_pdf(payload: bytes) -> ExtractedText:
    pages = []
    pages_without_text = []
    text_length = 0
    try:
        with pdfplumber.open(BytesIO(payload)) as document:
            if len(document.pages) > MAX_PDF_PAGES:
                raise InputDocumentError(f"В PDF больше {MAX_PDF_PAGES} страниц.", 413)
            for page in document.pages:
                raw_text = page.extract_text(layout=True)
                page.close()
                text = "\n".join(line.rstrip() for line in raw_text.splitlines()).strip("\n")
                if not any(character.isalnum() for character in text):
                    pages_without_text.append(page.page_number)
                    continue
                text_length += len(text) + 2
                if text_length > MAX_TEXT_LENGTH:
                    raise InputDocumentError("Документ содержит слишком много текста.", 413)
                pages.append(text)
    except InputDocumentError:
        raise
    except (PdfminerException, PSException, ValueError, OSError) as exc:
        if isinstance(exc, PDFPasswordIncorrect) or isinstance(exc.__context__, PDFPasswordIncorrect):
            raise InputDocumentError("PDF защищён паролем. Загрузите копию без пароля.") from exc
        raise InputDocumentError("Не удалось прочитать PDF. Проверьте, что документ открывается.") from exc

    if not pages:
        raise InputDocumentError("В PDF нет доступного текстового слоя. Нужен PDF с текстом.")
    return ExtractedText("\n\n".join(pages), tuple(pages_without_text))


def extract_doc(payload: bytes) -> ExtractedText:
    if not payload.startswith(bytes.fromhex("D0CF11E0A1B11AE1")):
        raise InputDocumentError("Содержимое файла не соответствует формату DOC.")
    office = shutil.which("soffice") or shutil.which("libreoffice")
    textutil = shutil.which("textutil")
    if not office and not textutil:
        raise InputDocumentError("Для чтения DOC на сервере нужен LibreOffice. Можно загрузить копию в DOCX.", 503)
    with TemporaryDirectory() as directory:
        source = Path(directory) / "contract.doc"
        target = source.with_suffix(".docx")
        source.write_bytes(payload)
        if office:
            profile = (source.parent / "profile").as_uri()
            command = [office, f"-env:UserInstallation={profile}", "--headless", "--convert-to",
                       "docx", "--outdir", directory, str(source)]
        else:
            command = [textutil, "-format", "doc", "-convert", "docx", "-output", str(target), str(source)]
        try:
            subprocess.run(command, check=True, capture_output=True, timeout=60)
            if not target.is_file():
                raise InputDocumentError("Не удалось преобразовать DOC в DOCX.")
            if target.stat().st_size > MAX_DOCX_EXPANDED_BYTES:
                raise InputDocumentError("Документ слишком велик после конвертации.", 413)
            return extract_docx(target.read_bytes(), converted_doc=True)
        except (subprocess.SubprocessError, OSError) as exc:
            raise InputDocumentError("Не удалось преобразовать DOC. Проверьте, что файл открывается в Word.") from exc


def extract_document(filename: str, payload: bytes) -> tuple[DocumentFormat, ExtractedText]:
    extension = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if extension not in ("doc", "docx", "pdf"):
        raise InputDocumentError("Загрузите файл в формате DOC, DOCX или PDF.", 415)
    if not payload:
        raise InputDocumentError("Файл пустой.")
    if len(payload) > MAX_UPLOAD_BYTES:
        raise InputDocumentError("Максимальный размер файла — 20 МБ.", 413)
    if extension == "pdf" and b"%PDF-" not in payload[:1024]:
        raise InputDocumentError("Содержимое файла не соответствует формату PDF.")

    result = {"doc": extract_doc, "docx": extract_docx, "pdf": extract_pdf}[extension](payload)
    text = result.text.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    if not any(character.isalnum() for character in text):
        raise InputDocumentError("В документе нет текста для разбора.")
    if len(text) > MAX_TEXT_LENGTH:
        raise InputDocumentError("Документ содержит слишком много текста.", 413)
    offsets = legacy_cell_offsets(payload, text) if extension == "doc" else []
    return extension, ExtractedText(text, result.pages_without_text, tuple(map(tuple, offsets)))
