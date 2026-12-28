"""Локальная переоценка пар вопрос–фрагмент для экспериментов E5 и E6."""
import math

MODEL = "BAAI/bge-reranker-v2-m3"
REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
MAX_LENGTH = 512


class Reranker:
    def __init__(self, device, batch_size, model_path=None):
        source = MODEL
        options = {"revision": REVISION}
        if model_path is not None:
            path = model_path.expanduser().resolve()
            if not path.is_dir():
                raise ValueError(f"Папка реранкера не найдена: {path}")
            source = str(path)
            options = {"local_files_only": True}

        # Обычный прогон E0–E2 не зависит от PyTorch и Transformers.
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:
            raise ValueError("Установите зависимости командой "
                             "python -m pip install -r eval/rag/requirements-reranker.txt") from exc

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = device
        self.batch_size = batch_size
        self.torch = torch
        print(f"Реранкер {source} · {device} · загрузка модели", flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained(source, **options)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            source, **options, use_safetensors=True
        ).to(device).eval()

    def rank(self, question, fragments, candidates):
        scores = []
        with self.torch.inference_mode():
            for start in range(0, len(candidates), self.batch_size):
                batch = candidates[start:start + self.batch_size]
                passages = [fragments[i][4] for i in batch]
                inputs = self.tokenizer([question] * len(batch), passages, padding=True,
                                        truncation="only_second", max_length=MAX_LENGTH,
                                        return_tensors="pt").to(self.device)
                logits = self.model(**inputs).logits.flatten().float().cpu().tolist()
                if len(logits) != len(batch) or not all(math.isfinite(x) for x in logits):
                    raise ValueError("Ожидается одна конечная оценка реранкера на каждый фрагмент.")
                scores.extend(logits)
        # При равенстве оценок сохраняем порядок исходной выдачи.
        return [i for i, _ in sorted(zip(candidates, scores, strict=True), key=lambda pair: -pair[1])]
