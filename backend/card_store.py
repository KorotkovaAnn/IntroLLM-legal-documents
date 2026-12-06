"""Сохранённые карточки привязаны к полному тексту конкретной редакции договора."""
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

CARD_DIR = Path(__file__).resolve().parents[1] / "data" / "cards"


def card_path(text: str) -> Path:
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return CARD_DIR / f"{digest}.json"


def read_card(text: str) -> dict | None:
    try:
        return json.loads(card_path(text).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


def save_card(text: str, result: dict) -> None:
    path = card_path(text)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    try:
        with temporary:
            json.dump(result, temporary, ensure_ascii=False)
        Path(temporary.name).replace(path)
    finally:
        Path(temporary.name).unlink(missing_ok=True)
