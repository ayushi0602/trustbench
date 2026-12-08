"""Train the TrustBench reliability classifier (Reliable / Needs Review / Unreliable).

Reproducible pipeline:
  1. Load data/eval/generated/training_data.csv (run build_training_data.py first).
  2. Split by QUESTION GROUP (GroupShuffleSplit, seed 42) into train / validation / test
     = ~60/20/20. All answer variants of one question land in the same split, so the
     model never sees a variant of a test question during training (no leakage).
  3. Fit two transparent baselines: Logistic Regression (standardised features) and a
     shallow Random Forest. Select by validation macro-F1.
  4. Refit the selected model on train+validation, evaluate ONCE on the held-out test set.
  5. Save model bundle (joblib) + a JSON report with precision/recall/F1, confusion
     matrix, coefficients / feature importances and a dataset disclosure.

DATASET DISCLOSURE: the data is SYNTHETIC. Labels come from how each answer variant was
constructed (see build_training_data.py), and the corpus is a small fictional sample.
Test-set numbers measure how well the model separates these constructed variants; they
are NOT estimates of real-world performance on production RAG traffic.

Usage:  python scripts/train_classifier.py
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import classification_report, confusion_matrix, f1_score  # noqa: E402
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from app.core.config import get_settings  # noqa: E402
from app.ml.classifier import FEATURES, LABELS, rule_label  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "eval" / "generated" / "training_data.csv"
SEED = 42


def split_groups(df: pd.DataFrame):
    outer = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    trval_idx, test_idx = next(outer.split(df, groups=df["group"]))
    trval = df.iloc[trval_idx]
    inner = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED)
    tr_idx, val_idx = next(inner.split(trval, groups=trval["group"]))
    return trval.iloc[tr_idx], trval.iloc[val_idx], df.iloc[test_idx]


def candidates() -> dict:
    return {
        "logistic_regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0, random_state=SEED)),
        "random_forest": RandomForestClassifier(
            n_estimators=300, max_depth=5, min_samples_leaf=3, class_weight="balanced", random_state=SEED),
    }


def explain(model, name: str) -> dict:
    if name == "logistic_regression":
        lr = model.named_steps["logisticregression"]
        return {"type": "coefficients (standardised features, per class)",
                "values": {cls: dict(zip(FEATURES, np.round(coef, 4).tolist())) for cls, coef in zip(lr.classes_, lr.coef_)}}
    return {"type": "impurity-based feature importance",
            "values": dict(zip(FEATURES, np.round(model.feature_importances_, 4).tolist()))}


def main() -> None:
    if not DATA.exists():
        sys.exit(f"{DATA} not found. Run: python scripts/build_training_data.py")
    df = pd.read_csv(DATA)
    train, val, test = split_groups(df)
    assert not (set(train["group"]) & set(test["group"])) and not (set(val["group"]) & set(test["group"]))
    X = lambda d: d[FEATURES].to_numpy(dtype=float)  # noqa: E731

    val_scores = {}
    for name, model in candidates().items():
        model.fit(X(train), train["label"])
        val_scores[name] = round(f1_score(val["label"], model.predict(X(val)), average="macro"), 4)
    best = max(val_scores, key=val_scores.get)
    print("Validation macro-F1:", val_scores, "-> selected:", best)

    trval = pd.concat([train, val])
    cv = cross_val_score(candidates()[best], X(trval), trval["label"], groups=trval["group"],
                         cv=GroupKFold(n_splits=5), scoring="f1_macro")
    model = candidates()[best].fit(X(trval), trval["label"])
    pred = model.predict(X(test))
    report = classification_report(test["label"], pred, labels=LABELS, output_dict=True, zero_division=0)
    cm = confusion_matrix(test["label"], pred, labels=LABELS).tolist()
    rule_pred = [rule_label(r[FEATURES].to_dict(), r["overall_score"]) for _, r in test.iterrows()]
    rule_f1 = f1_score(test["label"], rule_pred, labels=LABELS, average="macro")

    print("\nHeld-out TEST set classification report:")
    print(classification_report(test["label"], pred, labels=LABELS, zero_division=0))
    print("Confusion matrix (rows=true, cols=pred, order=%s):" % LABELS)
    print(np.array(cm))
    print(f"Rule-based fallback macro-F1 on the same test set: {rule_f1:.3f}")
    print(f"5-fold GroupKFold CV macro-F1 on train+val: {cv.mean():.3f} ± {cv.std():.3f}")

    meta = {
        "model_type": best,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": SEED,
        "split": {"train_rows": len(train), "validation_rows": len(val), "test_rows": len(test),
                  "train_groups": int(train["group"].nunique()), "validation_groups": int(val["group"].nunique()),
                  "test_groups": int(test["group"].nunique()), "method": "GroupShuffleSplit by question (no leakage)"},
        "validation_macro_f1": val_scores,
        "cv_macro_f1_mean": round(float(cv.mean()), 4), "cv_macro_f1_std": round(float(cv.std()), 4),
        "test_macro_f1": round(report["macro avg"]["f1-score"], 4),
        "test_accuracy": round(report["accuracy"], 4) if "accuracy" in report else None,
        "rule_fallback_test_macro_f1": round(float(rule_f1), 4),
        "dataset": {
            "rows": len(df), "label_counts": df["label"].value_counts().to_dict(),
            "synthetic": True,
            "disclosure": ("Synthetic, construction-labelled data: 12 answer variants (verbatim, paraphrase, missing/wrong "
                           "citation, partial hallucination, numeric contradiction, partial contradiction, fabricated, "
                           "uncited fabrication, off-topic answer, retrieval miss, evidence gap) generated from 36 QA "
                           "pairs + 8 out-of-scope questions over a small fictional sample corpus. Metrics measure "
                           "separation of these constructed variants only - not real-world performance."),
        },
    }
    out = {
        "meta": meta,
        "test_classification_report": report,
        "test_confusion_matrix": {"labels": LABELS, "matrix": cm},
        "explanation": explain(model, best),
    }
    settings = get_settings()
    joblib.dump({"model": model, "features": FEATURES, "meta": meta}, settings.classifier_path)
    report_path = settings.models_dir / "classifier_report.json"
    report_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved model to {settings.classifier_path}\nSaved report to {report_path}")


if __name__ == "__main__":
    main()
