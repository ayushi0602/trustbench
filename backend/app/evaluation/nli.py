"""Optional NLI (natural language inference) checker for contradiction detection.

Uses a small open cross-encoder (cross-encoder/nli-deberta-v3-xsmall, ~70M params,
Apache-2.0) via sentence-transformers. Outputs are softmax probabilities from the
model; they are model confidences, not calibrated probabilities of truth.
"""
from functools import lru_cache

import numpy as np

from app.core.logging import get_logger

log = get_logger("nli")


class NliChecker:
    def __init__(self, model_name: str):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name, device="cpu")
        id2label = {int(k): v.lower() for k, v in self.model.config.id2label.items()}
        self.idx = {v: k for k, v in id2label.items()}
        self.name = model_name

    def predict(self, pairs: list[tuple[str, str]]) -> list[dict]:
        """pairs = [(premise/evidence, hypothesis/claim)] -> [{contradiction, entailment, neutral}]"""
        if not pairs:
            return []
        logits = np.asarray(self.model.predict(pairs, show_progress_bar=False))
        logits = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
        return [{k: float(p[i]) for k, i in self.idx.items()} for p in probs]


@lru_cache(maxsize=2)
def load_nli(model_name: str) -> NliChecker | None:
    try:
        log.info("Loading NLI model %s", model_name)
        return NliChecker(model_name)
    except Exception as exc:  # offline, missing model, etc.
        log.warning("NLI model unavailable (%s); using heuristic contradiction checks", exc)
        return None
