"""Regression testing: re-run saved test cases and compare against the previous run.

Per case status:
  passed        label == Reliable, answer similarity to expected >= 0.60, expected source cited/retrieved
  failed        label == Unreliable, or similarity < 0.40, or an expected abstention did not abstain
  needs_review  everything in between
A case is a REGRESSION when its reliability score dropped by more than 0.05 versus the
previous run, or its status got worse (passed -> needs_review -> failed).
"""
from app.core.text import strip_citations
from app.db.repos import EvaluationRepo, RegressionRepo
from app.evaluation.service import EvaluationService
from app.rag.pipeline import INSUFFICIENT_EVIDENCE, RagPipeline

PASS_SIMILARITY = 0.60
FAIL_SIMILARITY = 0.40
SCORE_DROP = 0.05
STATUS_RANK = {"passed": 0, "needs_review": 1, "failed": 2}


def decide_status(label: str, similarity: float, source_hit: bool, abstained: bool, expect_abstain: bool) -> str:
    if expect_abstain:
        return "passed" if abstained else "failed"
    if abstained or label == "Unreliable" or similarity < FAIL_SIMILARITY:
        return "failed"
    if label == "Reliable" and similarity >= PASS_SIMILARITY and source_hit:
        return "passed"
    return "needs_review"


def is_regression(prev: dict | None, score: float, status: str) -> tuple[bool, float | None]:
    if not prev:
        return False, None
    delta = round(score - prev["overall_score"], 4)
    worse = STATUS_RANK[status] > STATUS_RANK[prev["status"]]
    return (delta < -SCORE_DROP or worse), delta


class RegressionRunner:
    def __init__(self, pipeline: RagPipeline, evaluation: EvaluationService, evals: EvaluationRepo, repo: RegressionRepo):
        self.pipeline = pipeline
        self.evaluation = evaluation
        self.evals = evals
        self.repo = repo

    def run(self, cfg: dict, case_ids: list[int] | None = None) -> dict:
        cases = [c for c in self.repo.list_cases() if not case_ids or c["id"] in case_ids]
        if not cases:
            raise ValueError("No regression cases to run.")
        emb = self.pipeline.embedder
        results = []
        for case in cases:
            rag = self.pipeline.answer(case["question"], cfg)
            retrieved = [r.__dict__ for r in rag.retrieved]
            ev = self.evaluation.evaluate(case["question"], rag.answer, rag.retrieved, rag.answer_mode, kb=self.pipeline.kb)
            eval_id = self.evals.save(case["question"], rag.answer, rag.answer_mode, "regression", ev, retrieved)
            a, b = emb.encode([strip_citations(rag.answer), strip_citations(case["expected_answer"])])
            similarity = round(float(a @ b), 4)
            cited = [r for r in rag.retrieved if r.used_in_answer] or rag.retrieved[:1]
            expected_sources = case["expected_sources"]
            source_hit = (not expected_sources) or any(r.filename in expected_sources for r in cited)
            expect_abstain = INSUFFICIENT_EVIDENCE.lower()[:40] in case["expected_answer"].lower()
            label = ev["classification"]["label"]
            status = decide_status(label, similarity, source_hit, ev["abstained"], expect_abstain)
            prev = self.repo.last_result(case["id"])
            regression, delta = is_regression(prev, ev["overall_score"], status)
            notes = []
            if regression:
                notes.append(f"Score {prev['overall_score']:.2f} -> {ev['overall_score']:.2f}"
                             + (f", status {prev['status']} -> {status}" if prev["status"] != status else ""))
            if not source_hit:
                notes.append("Expected source not cited.")
            if ev["attribution"]["primary"]:
                notes.append(ev["attribution"]["primary"])
            results.append({
                "case_id": case["id"], "evaluation_id": eval_id, "answer": rag.answer,
                "overall_score": ev["overall_score"], "label": label, "answer_similarity": similarity,
                "source_hit": source_hit, "status": status, "previous_score": prev["overall_score"] if prev else None,
                "score_delta": delta, "is_regression": regression, "notes": "; ".join(notes),
            })
        config = {k: cfg[k] for k in ("top_k", "chunk_size", "chunk_overlap", "generation_mode",
                                      "min_retrieval_score", "min_keyword_coverage", "max_answer_sentences",
                                      "injection_filter")}
        run_id = self.repo.save_run(config, results)
        return self.repo.get_run(run_id)
