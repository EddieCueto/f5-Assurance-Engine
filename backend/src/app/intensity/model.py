"""Local NLP intensity models (no API keys).

* ZeroShotScorer  - NLI cross-encoder (DeBERTa-v3 zero-shot): P(entailment) of an importance hypothesis.
* RegressionScorer - a fine-tuned (Distil)BERT regression head produced by scripts/train_intensity.py.
"""

from __future__ import annotations

import hashlib
import os
import threading
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from ..config import STATE_DIR
from ..model_registry import ZEROSHOT

torch.set_num_threads(int(os.environ.get("TORCH_THREADS") or os.cpu_count() or 4))

ZEROSHOT_MODEL, ZEROSHOT_REVISION = ZEROSHOT
FINETUNED_DIR = Path(os.environ.get("INTENSITY_MODEL_DIR", STATE_DIR / "models" / "intensity"))
# Score = max over hypotheses: the first preserves a severity gradient for free-text events, the second
# catches structured records whose problem is a missed target/threshold.
HYPOTHESES = [
    "This text describes a serious failure, outage, risk or compliance breach.",
    "Something is wrong or a requirement is not met.",
]
_H_ID = hashlib.sha1("|".join(HYPOTHESES).encode()).hexdigest()[:8]


class ZeroShotScorer:
    name = f"zeroshot:{ZEROSHOT_MODEL}:{_H_ID}"

    def __init__(self):
        self.tok = AutoTokenizer.from_pretrained(ZEROSHOT_MODEL, revision=ZEROSHOT_REVISION)
        self.model = AutoModelForSequenceClassification.from_pretrained(ZEROSHOT_MODEL, revision=ZEROSHOT_REVISION).eval()
        labels = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        self.entail = labels.get("entailment", 0)

    @torch.inference_mode()
    def score(self, texts: list[str], batch_size: int = 32) -> list[float]:
        out = []
        for i in range(0, len(texts), batch_size):
            chunk = texts[i : i + batch_size]
            per_h = []
            for h in HYPOTHESES:
                enc = self.tok(chunk, [h] * len(chunk), truncation="only_first", max_length=256, padding=True, return_tensors="pt")
                probs = self.model(**enc).logits.softmax(-1)[:, self.entail]
                per_h.append(probs)
            out.extend(torch.stack(per_h).max(0).values.tolist())
        return out


class RegressionScorer:
    def __init__(self, path: Path):
        self.name = f"finetuned:{path.name}:{(path / 'VERSION').read_text().strip() if (path / 'VERSION').exists() else '0'}"
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path).eval()

    @torch.inference_mode()
    def score(self, texts: list[str], batch_size: int = 64) -> list[float]:
        out = []
        for i in range(0, len(texts), batch_size):
            enc = self.tok(texts[i : i + batch_size], truncation=True, max_length=256, padding=True, return_tensors="pt")
            out.extend(torch.sigmoid(self.model(**enc).logits.squeeze(-1)).tolist())
        return out


_scorer = None
_lock = threading.Lock()


def get_scorer(reload: bool = False):
    """Fine-tuned model if present, otherwise zero-shot."""
    global _scorer
    with _lock:
        if _scorer is None or reload:
            if (FINETUNED_DIR / "config.json").exists():
                _scorer = RegressionScorer(FINETUNED_DIR)
            else:
                _scorer = ZeroShotScorer()
        return _scorer
