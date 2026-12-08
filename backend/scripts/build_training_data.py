"""Build the (synthetic, construction-labelled) reliability dataset.

For each QA pair in data/eval/qa_dataset.jsonl we create controlled answer
variants whose label is defined by HOW THE ANSWER WAS CONSTRUCTED, not by the
heuristic scores - so the classifier is not trained to reproduce its own inputs:

  variant                 label          expected failure
  clean_verbatim          Reliable       -
  clean_paraphrase        Reliable       -
  missing_citation        Needs Review   Citation Failure
  wrong_citation          Needs Review   Citation Failure
  partial_hallucination   Needs Review   Generation Failure
  numeric_contradiction   Unreliable     Generation Failure
  fabricated_answer       Unreliable     Generation Failure
  partial_contradiction   Unreliable     Generation Failure  (correct paraphrase + a number-altered claim)
  uncited_fabrication     Unreliable     Generation Failure  (fabricated answer + unsupported addition, no citations)
  off_topic_answer        Needs Review   Generation Failure  (a true, cited sentence from the retrieved context
                                                              that answers a DIFFERENT question)
  retrieval_miss          Unreliable     Retrieval Failure   (correct answer, but the retrieved
                                                              context came from an unrelated question)
  evidence_gap            Unreliable     Evidence Failure    (data/eval/evidence_gap_cases.jsonl:
                                                              the KB does not contain the answer)

Every row is evaluated with the real TrustBench pipeline (MiniLM embeddings,
FAISS retrieval, NLI contradiction model if available). Output:
data/eval/generated/training_data.csv

Usage:  python scripts/build_training_data.py
"""
import json
import random
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from app.core.config import get_settings  # noqa: E402
from app.core.logging import setup_logging  # noqa: E402
from app.db.database import Database  # noqa: E402
from app.db.settings_repo import DEFAULTS  # noqa: E402
from app.evaluation.metrics import Evaluator  # noqa: E402
from app.evaluation.nli import load_nli  # noqa: E402
from app.evaluation.service import EvaluationService  # noqa: E402
from app.ml.classifier import FEATURES, ReliabilityClassifier  # noqa: E402
from app.rag.embeddings import build_embedder  # noqa: E402
from app.rag.knowledge_base import KnowledgeBase  # noqa: E402
from app.rag.pipeline import RagPipeline  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = ROOT / "data" / "eval"
OUT = EVAL_DIR / "generated" / "training_data.csv"
SEED = 42

LABELS = {
    "clean_verbatim": ("Reliable", None),
    "clean_paraphrase": ("Reliable", None),
    "missing_citation": ("Needs Review", "Citation Failure"),
    "wrong_citation": ("Needs Review", "Citation Failure"),
    "partial_hallucination": ("Needs Review", "Generation Failure"),
    "numeric_contradiction": ("Unreliable", "Generation Failure"),
    "fabricated_answer": ("Unreliable", "Generation Failure"),
    "partial_contradiction": ("Unreliable", "Generation Failure"),
    "uncited_fabrication": ("Unreliable", "Generation Failure"),
    "off_topic_answer": ("Needs Review", "Generation Failure"),
    "retrieval_miss": ("Unreliable", "Retrieval Failure"),
    "evidence_gap": ("Unreliable", "Evidence Failure"),
}
_NUM = re.compile(r"(?<![A-Za-z\-])(\d[\d,]*(?:\.\d+)?)")


def alter_number(text: str) -> str | None:
    m = _NUM.search(text)
    if not m:
        return None
    raw = m.group(1)
    val = float(raw.replace(",", ""))
    new = val * 2 if val != 0 else 7
    new_s = f"{new:,.0f}" if "," in raw else (str(int(new)) if new.is_integer() else f"{new:g}")
    return text[: m.start(1)] + new_s + text[m.end(1):]


def source_rank(retrieved, source: str, answer: str) -> int | None:
    for r in retrieved:
        if r.filename == source and answer[:60] in r.text.replace("\n", " "):
            return r.rank
    for r in retrieved:
        if r.filename == source:
            return r.rank
    return None


def main() -> None:
    setup_logging("WARNING")
    rng = random.Random(SEED)
    settings = get_settings()
    embedder = build_embedder("sentence-transformers", settings.embedding_model)
    nli = load_nli(settings.nli_model) if settings.nli_enabled else None
    cfg = dict(DEFAULTS)

    with tempfile.TemporaryDirectory() as tmp:
        db = Database(Path(tmp) / "build.db")
        kb = KnowledgeBase(db, embedder)
        for p in sorted(settings.sample_docs_dir.glob("*.txt")):
            kb.add_document(p.name, p.read_bytes(), cfg["chunk_size"], cfg["chunk_overlap"])
        pipe = RagPipeline(kb, embedder, settings.ollama_base_url)
        # Classifier deliberately absent: we only need metrics + attribution here.
        service = EvaluationService(Evaluator(embedder, nli), ReliabilityClassifier(Path(tmp) / "none.joblib"))

        qa = [json.loads(line) for line in (EVAL_DIR / "qa_dataset.jsonl").open()]
        gaps = [json.loads(line) for line in (EVAL_DIR / "evidence_gap_cases.jsonl").open()]
        retrieved_by_q = {r["id"]: pipe.retrieve(r["question"], cfg["top_k"]) for r in qa + gaps}

        rows = []

        def add(group, qid, variant, question, answer, retrieved, source=""):
            ev = service.evaluate(question, answer, retrieved, "", kb=kb)
            label, exp_fail = LABELS[variant]
            rows.append({
                "group": group, "qid": qid, "variant": variant, "label": label, "expected_failure": exp_fail or "",
                "question": question, "answer": answer, "source": source,
                **{f: ev["features"][f] for f in FEATURES},
                "overall_score": ev["overall_score"],
                "predicted_failure": ev["attribution"]["primary"] or "",
                "rule_label": ev["rule_label"],
            })

        hit = 0
        for r in qa:
            ret = retrieved_by_q[r["id"]]
            rank = source_rank(ret, r["source"], r["expected_answer"])
            hit += rank is not None
            rank = rank or 1
            wrong = next((x.rank for x in ret if x.filename != r["source"]), (rank % len(ret)) + 1)
            q, a = r["question"], r["expected_answer"]
            add(r["id"], r["id"], "clean_verbatim", q, f"{a} [{rank}]", ret, r["source"])
            add(r["id"], r["id"], "clean_paraphrase", q, f"{r['paraphrase']} [{rank}]", ret, r["source"])
            add(r["id"], r["id"], "missing_citation", q, a, ret, r["source"])
            add(r["id"], r["id"], "wrong_citation", q, f"{a} [{wrong}]", ret, r["source"])
            add(r["id"], r["id"], "partial_hallucination", q, f"{a} [{rank}] {r['fabricated_addition']} [{rank}]", ret,
                r["source"])
            altered = alter_number(a)
            if altered:
                add(r["id"], r["id"], "numeric_contradiction", q, f"{altered} [{rank}]", ret, r["source"])
            if altered:
                add(r["id"], r["id"], "partial_contradiction", q, f"{r['paraphrase']} [{rank}] {altered} [{rank}]", ret,
                    r["source"])
            add(r["id"], r["id"], "uncited_fabrication", q, f"{r['fabricated_answer']} {r['fabricated_addition']}", ret,
                r["source"])
            add(r["id"], r["id"], "fabricated_answer", q, f"{r['fabricated_answer']} [{rank}]", ret, r["source"])
            # Off-topic: the expected answer of another question whose source chunk was also retrieved.
            for o in rng.sample(qa, len(qa)):
                if o["id"] == r["id"]:
                    continue
                orank = next((x.rank for x in ret if o["expected_answer"][:60] in x.text.replace("\n", " ")), None)
                if orank:
                    add(r["id"], r["id"], "off_topic_answer", q, f"{o['expected_answer']} [{orank}]", ret, r["source"])
                    break
            other = rng.choice([o for o in qa if o["source"] != r["source"]])
            add(r["id"], r["id"], "retrieval_miss", q, f"{a} [1]", retrieved_by_q[other["id"]], r["source"])
        for g in gaps:
            add(g["id"], g["id"], "evidence_gap", g["question"], f"{g['fabricated_answer']} [1]", retrieved_by_q[g["id"]])

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)
    print(f"Wrote {len(df)} rows to {OUT}")
    print(f"Source document retrieved in top-{cfg['top_k']} for {hit}/{len(qa)} questions")
    print(df["label"].value_counts().to_string())
    print("\nMean features by variant:")
    print(df.groupby("variant")[FEATURES + ["overall_score"]].mean().round(2).to_string())

    # Measured failure-attribution accuracy on the constructed failure cases.
    fail = df[df["expected_failure"] != ""]
    acc = float((fail["expected_failure"] == fail["predicted_failure"]).mean())
    clean = df[df["expected_failure"] == ""]
    fp = float((clean["predicted_failure"] != "").mean())
    print(f"\nAttribution accuracy on {len(fail)} constructed failure cases: {acc:.3f}")
    print(f"Clean answers wrongly flagged with a failure: {fp:.3f} ({len(clean)} cases)")
    print(pd.crosstab(fail["expected_failure"], fail["predicted_failure"].replace("", "None")).to_string())
    report = {
        "rows": len(df), "attribution_accuracy": round(acc, 4), "attribution_cases": len(fail),
        "clean_false_positive_rate": round(fp, 4), "clean_cases": len(clean),
        "per_category_accuracy": {k: round(float((g["expected_failure"] == g["predicted_failure"]).mean()), 4)
                                  for k, g in fail.groupby("expected_failure")},
        "confusion": pd.crosstab(fail["expected_failure"], fail["predicted_failure"].replace("", "None")).to_dict(),
        "note": "Measured on synthetic, construction-labelled cases built from the sample corpus. "
                "Not an estimate of real-world performance.",
    }
    (OUT.parent / "attribution_report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
