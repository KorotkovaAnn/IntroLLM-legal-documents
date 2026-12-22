"""Извлечение карточки договора из файла DOC, DOCX или PDF."""
import argparse
import json
from pathlib import Path

from openai import OpenAIError

from .common.parsers import extract_document
from .common.segment import segment_text
from .fields.card_store import save_card
from .fields.extractor import extract_fields


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, help="Договор DOC, DOCX или PDF")
    path = parser.parse_args().file
    try:
        _, extracted = extract_document(path.name, path.read_bytes())
        result = extract_fields(segment_text(extracted.text), table_offsets=extracted.table_offsets)
        save_card(extracted.text, result)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")
    except OpenAIError as exc:
        parser.exit(1, f"Ошибка провайдера ({type(exc).__name__}). Проверьте .env и поддержку json_schema.\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))
