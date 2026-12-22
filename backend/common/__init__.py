"""Общие пути, чтение документов и работа с моделями."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
TEXT_DIR = DATA_DIR / "doc-txt"
DEMO_DIR = DATA_DIR / "demo"
# Первые 32 знака SHA-256 текста. Новая редакция получает отдельный индекс поиска.
DEMO_ID = "e482028ba174b652813f29fa7e4f2853"
