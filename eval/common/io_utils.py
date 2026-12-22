"""Чтение и атомарная запись JSON-отчётов."""
import json


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def load(path):
    return json.loads(path.read_bytes()) if path.exists() else {}
