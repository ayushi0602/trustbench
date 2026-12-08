import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from app.ml.classifier import FEATURES, LABELS, ReliabilityClassifier, rule_label

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import train_classifier  # noqa: E402


def _synthetic_df(n_groups=30, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_groups):
        for label, base in [("Reliable", 0.95), ("Needs Review", 0.65), ("Unreliable", 0.2)]:
            f = {k: float(np.clip(base + rng.normal(0, 0.05), 0, 1)) for k in FEATURES}
            f["contradiction_count"] = 1 if label == "Unreliable" else 0
            f["unsupported_claim_count"] = {"Reliable": 0, "Needs Review": 1, "Unreliable": 2}[label]
            f["unsupported_number_count"] = 0
            rows.append({"group": f"g{g}", "label": label, "overall_score": base, **f})
    return pd.DataFrame(rows)


def test_group_split_has_no_leakage():
    df = _synthetic_df()
    train, val, test = train_classifier.split_groups(df)
    assert len(train) + len(val) + len(test) == len(df)
    assert not set(train.group) & set(test.group)
    assert not set(val.group) & set(test.group)
    assert not set(train.group) & set(val.group)


def test_train_save_load_predict(tmp_path):
    df = _synthetic_df()
    model = train_classifier.candidates()["logistic_regression"].fit(df[FEATURES].to_numpy(), df["label"])
    path = tmp_path / "clf.joblib"
    joblib.dump({"model": model, "features": FEATURES, "meta": {"model_type": "logistic_regression"}}, path)
    clf = ReliabilityClassifier(path)
    assert clf.available
    good = {k: 0.95 for k in FEATURES} | {"contradiction_count": 0, "unsupported_claim_count": 0,
                                          "unsupported_number_count": 0}
    out = clf.predict(good, 0.95)
    assert out["label"] == "Reliable" and out["source"] == "ml_classifier"
    assert abs(sum(out["probabilities"].values()) - 1) < 1e-6
    assert set(out["probabilities"]) == set(LABELS)
    assert "coefficients" in train_classifier.explain(model, "logistic_regression")["type"]


def test_missing_model_uses_rule_fallback(tmp_path):
    clf = ReliabilityClassifier(tmp_path / "missing.joblib")
    assert not clf.available and not clf.info()["available"]
    bad = {k: 0.2 for k in FEATURES} | {"contradiction_count": 1, "unsupported_claim_count": 2,
                                        "unsupported_number_count": 1}
    assert clf.predict(bad, 0.2) == {"label": "Unreliable", "source": "rule_fallback", "probabilities": None}


def test_rule_label_thresholds():
    f = {"contradiction_count": 0, "evidence_coverage": 1.0, "unsupported_claim_count": 0, "citation_coverage": 1.0}
    assert rule_label(f, 0.9) == "Reliable"
    assert rule_label({**f, "citation_coverage": 0.0}, 0.8) == "Needs Review"
    assert rule_label({**f, "contradiction_count": 1}, 0.9) == "Unreliable"


def test_shipped_model_loads_if_present():
    from app.core.config import PROJECT_ROOT

    path = PROJECT_ROOT / "models" / "reliability_classifier.joblib"
    if path.exists():
        clf = ReliabilityClassifier(path)
        assert clf.available and clf.info()["dataset"]["synthetic"] is True
