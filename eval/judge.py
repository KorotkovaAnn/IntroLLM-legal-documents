"""Совместимость с командой python -m eval.judge."""
from .fields.judge import main


if __name__ == "__main__":
    raise SystemExit(main())
