"""Evaluation metrics + failure attribution (real MiniLM embeddings, heuristic contradiction checks)."""
import pytest

from app.evaluation.attribution import CITATION, EVIDENCE, GENERATION, RETRIEVAL, attribute_failures
from app.evaluation.metrics import Evaluator
from app.evaluation.service import EvaluationService
from app.ml.classifier import ReliabilityClassifier
from app.rag.pipeline import RagPipeline

Q = "How long is the Aurora X1 warranty?"
GOOD = "The Aurora X1 includes a limited warranty of 24 months from the date of purchase."


@pytest.fixture(scope="module")
def setup(real_kb, real_embedder, tmp_path_factory):
    pipe = RagPipeline(real_kb, real_embedder, "")
    svc = EvaluationService(Evaluator(real_embedder, None),
                            ReliabilityClassifier(tmp_path_factory.mktemp("m") / "none.joblib"))
    return pipe, svc


def _rank(retrieved, needle):
    return next(r.rank for r in retrieved if needle in r.text)


def run(setup, question, answer, retrieved=None, mode=""):
    pipe, svc = setup
    retrieved = retrieved or pipe.retrieve(question, 4)
    return svc.evaluate(question, answer, retrieved, mode, kb=pipe.kb), retrieved


def test_supported_cited_answer_scores_high(setup):
    pipe, _ = setup
    ret = pipe.retrieve(Q, 4)
    ev, _ = run(setup, Q, f"{GOOD} [{_rank(ret, '24 months')}]", ret)
    s = ev["scores"]
    assert s["evidence_coverage"] == 1.0
    assert s["citation_coverage"] == 1.0
    assert s["factual_consistency"] == 1.0
    assert s["retrieval_relevance"] > 0.6 and s["context_sufficiency"] > 0.8
    assert ev["overall_score"] > 0.85
    assert ev["attribution"]["primary"] is None
    assert ev["classification"]["label"] == "Reliable"
    assert ev["classification"]["source"] == "rule_fallback"   # no trained model in this test


def test_missing_and_invalid_citations(setup):
    ev, _ = run(setup, Q, GOOD)
    assert ev["claims"][0]["citation_status"] == "missing"
    assert ev["scores"]["citation_coverage"] == 0.0
    assert ev["attribution"]["primary"] == CITATION
    ev, _ = run(setup, Q, f"{GOOD} [9]")
    assert ev["claims"][0]["citation_status"] == "invalid"


def test_numeric_contradiction_detected(setup):
    pipe, _ = setup
    ret = pipe.retrieve(Q, 4)
    r = _rank(ret, "24 months")
    ev, _ = run(setup, Q, f"The Aurora X1 includes a limited warranty of 36 months from the date of purchase. [{r}]", ret)
    c = ev["claims"][0]
    assert c["contradiction"] and "Numeric mismatch" in c["contradiction_reason"]
    assert c["unsupported_numbers"] == ["36"]
    assert ev["scores"]["factual_consistency"] == 0.0
    assert ev["overall_score"] <= 0.5
    assert ev["attribution"]["primary"] == GENERATION


def test_fabricated_claim_is_hallucination_indicator(setup):
    pipe, _ = setup
    ret = pipe.retrieve(Q, 4)
    r = _rank(ret, "24 months")
    ev, _ = run(setup, Q, f"{GOOD} [{r}] The warranty also includes free annual servicing by a Lumora technician. [{r}]",
                ret)
    h = ev["hallucination"]
    assert h["unsupported_claim_count"] == 1
    assert "servicing" in h["unsupported_claims"][0]
    assert ev["scores"]["evidence_coverage"] == 0.5
    assert ev["attribution"]["primary"] in (GENERATION, EVIDENCE)


def test_abstention_handling(setup):
    ev, _ = run(setup, "What is the capital of Peru?",
                "I could not find sufficient evidence in the knowledge base to answer this question.", mode="fallback")
    assert ev["abstained"] and ev["num_claims"] == 0
    assert ev["classification"]["source"] == "abstention_rule"


def test_retrieval_failure_with_wrong_context(setup):
    pipe, _ = setup
    wrong = pipe.retrieve("How does wind power change with wind speed?", 4)
    ev, _ = run(setup, Q, f"{GOOD} [1]", wrong)
    assert ev["scores"]["context_sufficiency"] < 0.45
    assert ev["attribution"]["primary"] == RETRIEVAL


def test_kb_probe_finds_unretrieved_evidence(setup):
    pipe, svc = setup
    # Context about the Aurora manual, but the claim comes from the retention policy.
    ret = pipe.retrieve("How do I factory reset the Aurora X1?", 2)
    ev = svc.evaluate("How do I factory reset the Aurora X1 and how long is telemetry kept?",
                      "Thermostat telemetry data is retained for 18 months and then deleted. [1]", ret, kb=pipe.kb)
    assert ev["kb_probe"] and ev["kb_probe"][0]["filename"] == "data_retention_policy.txt"
    assert ev["attribution"]["primary"] == RETRIEVAL


def _fake_ev(**over):
    ev = {
        "scores": {"retrieval_relevance": 0.9, "evidence_coverage": 1.0, "citation_coverage": 1.0,
                   "factual_consistency": 1.0, "context_sufficiency": 0.9},
        "hallucination": {"unsupported_claim_count": 0},
        "claims": [{"text": "c", "supported": True, "contradiction": False, "citation_status": "correct",
                    "support_score": 0.9, "unsupported_numbers": [], "best_evidence": None, "citations": [1],
                    "contradiction_reason": ""}],
        "retrieval_detail": {"chunk_scores": [0.7], "missing_question_terms": [], "best_sentence_similarity": 0.7},
        "abstained": False,
    }
    for k, v in over.items():
        ev[k] = v
    return ev


def test_attribution_rules_pure():
    assert attribute_failures(_fake_ev())["primary"] is None
    unsupported = [{"text": "x", "supported": False, "contradiction": False, "citation_status": "unsupported_by_cited",
                    "support_score": 0.3, "unsupported_numbers": [], "best_evidence": None, "citations": [1],
                    "contradiction_reason": ""}]
    s_mid = {"retrieval_relevance": 0.6, "evidence_coverage": 0.0, "citation_coverage": 0.0,
             "factual_consistency": 1.0, "context_sufficiency": 0.6}
    assert attribute_failures(_fake_ev(scores=s_mid, claims=unsupported))["primary"] == EVIDENCE
    s_high = {**s_mid, "context_sufficiency": 0.95}
    assert attribute_failures(_fake_ev(scores=s_high, claims=unsupported))["primary"] == GENERATION
    s_low = {**s_mid, "context_sufficiency": 0.2}
    assert attribute_failures(_fake_ev(scores=s_low, claims=unsupported))["primary"] == RETRIEVAL
    contra = [{**unsupported[0], "contradiction": True, "contradiction_reason": "Numeric mismatch"}]
    assert attribute_failures(_fake_ev(scores=s_mid, claims=contra))["primary"] == GENERATION


@pytest.mark.real_model
def test_nli_contradiction(real_embedder, real_kb):
    from app.evaluation.nli import load_nli

    nli = load_nli("cross-encoder/nli-deberta-v3-xsmall")
    if nli is None:
        pytest.skip("NLI model not available offline")
    ev = Evaluator(real_embedder, nli)
    pipe = RagPipeline(real_kb, real_embedder, "")
    q = "Does Lumora sell customer data?"
    ret = pipe.retrieve(q, 4)
    good = ev.evaluate(q, "Lumora does not sell customer data. [1]", ret)
    bad = ev.evaluate(q, "Lumora sells customer data to marketing partners. [1]", ret)
    assert good["scores"]["factual_consistency"] == 1.0
    assert bad["claims"][0]["contradiction"]
