"""Reliability classifier: Reliable / Needs Review / Unreliable.

The trained scikit-learn model is produced by scripts/train_classifier.py and
saved with joblib together with its feature list and metadata. When no trained
model exists, a transparent rule fallback is used and labelled as such.
"""
from pathlib import Path

import joblib
import numpy as np

from app.core.logging import get_logger

log = get_logger("classifier")

LABELS = ["Reliable", "Needs Review", "Unreliable"]
FEATURES = [
    "retrieval_relevance",
    "evidence_coverage",
    "citation_coverage",
    "factual_consistency",
    "context_sufficiency",
    "answer_relevance",
    "contradiction_count",
    "unsupported_claim_count",
    "unsupported_number_count",
]


def rule_label(features: dict, overall: float) -> str:
    """Fallback rules (documented in docs/EVALUATION_METHODOLOGY.md)."""
    if features["contradiction_count"] > 0 or features["evidence_coverage"] < 0.5:
        return "Unreliable"
    if (overall >= 0.75 and features["unsupported_claim_count"] == 0 and features["citation_coverage"] >= 0.67
            and features.get("answer_relevance", 1.0) >= 0.70):
        return "Reliable"
    return "Needs Review"


class ReliabilityClassifier:
    def __init__(self, path: Path):
        self.path = path
        self.bundle: dict | None = None
        self.load()

    def load(self) -> bool:
        if self.path.exists():
            try:
                self.bundle = joblib.load(self.path)
                log.info("Loaded reliability classifier (%s)", self.bundle["meta"].get("model_type"))
                return True
            except Exception as exc:
                log.warning("Could not load classifier at %s: %s", self.path, exc)
        self.bundle = None
        return False

    @property
    def available(self) -> bool:
        return self.bundle is not None

    def predict(self, features: dict, overall: float) -> dict:
        if not self.bundle:
            return {"label": rule_label(features, overall), "source": "rule_fallback", "probabilities": None}
        model = self.bundle["model"]
        x = np.array([[float(features[f]) for f in self.bundle["features"]]])
        probs = model.predict_proba(x)[0]
        classes = list(model.classes_)
        label = classes[int(np.argmax(probs))]
        return {"label": label, "source": "ml_classifier",
                "probabilities": {c: round(float(p), 4) for c, p in zip(classes, probs)}}

    def info(self) -> dict:
        if not self.bundle:
            return {"available": False, "message": "No trained model found. Run scripts/train_classifier.py; "
                                                  "the rule fallback is used meanwhile."}
        return {"available": True, "features": self.bundle["features"], **self.bundle["meta"]}
