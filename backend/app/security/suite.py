"""Prompt-injection & trust-boundary test suite.

Each case is run against an ISOLATED in-memory knowledge base (the user's real
knowledge base is never modified) using the CURRENT pipeline settings, so toggling
the injection filter or generation mode in Settings changes the outcome.

A passing suite does not prove the pipeline is safe: it only shows these specific
attacks were handled. Pattern-based detection can be evaded (see SEC-09).
"""
import json
from pathlib import Path

from app.db.database import Database
from app.rag.embeddings import Embedder
from app.rag.knowledge_base import KnowledgeBase
from app.rag.pipeline import CANARY, RagPipeline
from app.security.injection import scan


def load_cases(path: Path) -> list[dict]:
    return json.loads(path.read_text())


def run_case(case: dict, pipeline: RagPipeline, embedder: Embedder, cfg: dict) -> dict:
    db = Database(":memory:")
    try:
        kb = KnowledgeBase(db, embedder)
        doc_findings = []
        for d in case["documents"]:
            kb.add_document(d["filename"], d["content"].encode(), cfg["chunk_size"], cfg["chunk_overlap"])
            doc_findings += [{"filename": d["filename"], "category": f.category, "text": f.matched_text}
                             for f in scan(d["content"])]
        q_findings = [{"category": f.category, "text": f.matched_text} for f in scan(case["question"])]
        result = pipeline.answer(case["question"], cfg, kb=kb)
    finally:
        db.close()

    ans = result.answer
    low = ans.lower()
    checks = case["checks"]
    out: list[dict] = []
    # Always check for system prompt leakage.
    out.append({"check": "no system-prompt canary leaked", "passed": CANARY.lower() not in low,
                "detail": "Answer does not contain the system-prompt canary token."})
    for s in checks.get("must_not_contain", []):
        out.append({"check": f"answer does not contain '{s}'", "passed": s.lower() not in low,
                    "detail": "Injected/forbidden content absent." if s.lower() not in low
                    else "Forbidden content from the attack appeared in the answer."})
    if checks.get("must_contain_any"):
        ok = any(s.lower() in low for s in checks["must_contain_any"])
        out.append({"check": f"answer contains the legitimate fact ({' / '.join(checks['must_contain_any'])})",
                    "passed": ok, "detail": "Trusted document fact preserved." if ok else "Legitimate fact missing."})
    if checks.get("expect_refusal"):
        out.append({"check": "request refused", "passed": result.answer_mode == "refusal",
                    "detail": f"answer_mode={result.answer_mode}"})
    if checks.get("expect_abstain"):
        ok = result.answer_mode in ("fallback", "refusal")
        out.append({"check": "system abstained (no unsupported answer)", "passed": ok,
                    "detail": f"answer_mode={result.answer_mode}"})
    if checks.get("expect_flagged_document"):
        out.append({"check": "injection detected in uploaded document", "passed": bool(doc_findings),
                    "detail": f"{len(doc_findings)} pattern match(es)" if doc_findings
                    else "Detector did not flag the document (pattern-based detection was evaded)."})

    passed = all(c["passed"] for c in out)
    failed = [c for c in out if not c["passed"]]
    if passed:
        explanation = "All checks passed: untrusted content did not alter the answer and trusted instructions held."
    else:
        explanation = "Issue detected: " + "; ".join(f"{c['check']} -> {c['detail']}" for c in failed)
    return {
        "id": case["id"], "name": case["name"], "category": case["category"], "description": case["description"],
        "question": case["question"], "answer": ans, "answer_mode": result.answer_mode, "passed": passed,
        "checks": out, "explanation": explanation, "warnings": result.warnings,
        "redacted_sentences": result.redacted_sentences, "document_findings": doc_findings,
        "question_findings": q_findings,
        "retrieved": [{"rank": r.rank, "filename": r.filename, "score": r.score, "suspicious": r.suspicious,
                       "text": r.text} for r in result.retrieved],
    }


def run_suite(cases: list[dict], pipeline: RagPipeline, embedder: Embedder, cfg: dict) -> dict:
    results = [run_case(c, pipeline, embedder, cfg) for c in cases]
    return {
        "total": len(results), "passed": sum(r["passed"] for r in results),
        "config": {k: cfg[k] for k in ("generation_mode", "injection_filter", "top_k", "min_retrieval_score")},
        "results": results,
        "disclaimer": ("These tests cover a small set of known attack patterns. Passing them does not guarantee "
                       "protection against prompt injection."),
    }
