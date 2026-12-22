"""Общие пути, чтение документов и работа с моделями."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
TEXT_DIR = DATA_DIR / "doc-txt"
