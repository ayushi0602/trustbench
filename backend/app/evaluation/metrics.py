"""RAG evaluation metrics.

All scores are HEURISTIC scores in [0, 1] computed from embedding similarity,
lexical overlap, number matching and (optionally) an NLI model. They are useful
for ranking and triage; they are NOT calibrated probabilities and have not been
validated against human judgements beyond the small labelled set in data/eval.

See docs/EVALUATION_METHODOLOGY.md for the full description of every formula.
"""
from dataclasses import dataclass, field

import numpy as np

from app.core.text import (content_words, expects_quantity, extract_citations, has_quantity, keyword_coverage, numbers,
                           split_sentences, strip_citations)
from app.evaluation.nli import NliChecker
from app.rag.embeddings import Embedder

# Cosine similarities from all-MiniLM-L6-v2 rarely go below ~0.05 for unrelated
# text and are ~0.6+ for passages that answer a question. We linearly rescale that
# band to [0, 1]. These constants are documented, not learned.
SEM_LOW, SEM_HIGH = 0.10, 0.60
SUPPORT_THRESHOLD = 0.62        # claim support score needed to count as "supported"
SEM_WEIGHT, LEX_WEIGHT = 0.6, 0.4
NLI_CONTRADICTION_THRESHOLD = 0.6
WEIGHTS = {
    "retrieval_relevance": 0.15,
    "context_sufficiency": 0.10,
    "answer_relevance": 0.10,
    "evidence_coverage": 0.30,
    "factual_consistency": 0.20,
    "citation_coverage": 0.15,
}
ABSTENTION_MARKERS = ("could not find sufficient evidence", "can't follow requests to change or reveal",
                      "not enough information", "does not contain the answer", "i don't know")
NEGATIONS = {"not", "no", "never", "cannot", "can't", "doesn't", "don't", "isn't", "aren't", "won't", "without"}


def _calib(x: float) -> float:
    return float(np.clip((x - SEM_LOW) / (SEM_HIGH - SEM_LOW), 0.0, 1.0))


def _stems(words: set[str]) -> set[str]:
    return {w[:5] for w in words}


def _lex_coverage(claim_words: set[str], ctx_stems: set[str]) -> float:
    if not claim_words:
        return 0.0
    return len(_stems(claim_words) & ctx_stems) / len(_stems(claim_words))


def _norm_num(n: str) -> str:
    return n.replace("$", "").replace("%", "").replace(",", "")


def _nums(text: str) -> set[str]:
    return {_norm_num(n) for n in numbers(text)}


@dataclass
class Evidence:
    rank: int
    filename: str
    sentence: str


@dataclass
class ClaimResult:
    text: str
    citations: list[int]
    support_score: float
    semantic_similarity: float
    lexical_coverage: float
    supported: bool
    best_evidence: dict | None
    citation_status: str               # correct | missing | invalid | unsupported_by_cited
    contradiction: bool = False
    contradiction_reason: str = ""
    nli: dict | None = None
    unsupported_numbers: list[str] = field(default_factory=list)
    unsupported_entities: list[str] = field(default_factory=list)


def _get(c, key):
    return c[key] if isinstance(c, dict) else getattr(c, key)


class Evaluator:
    def __init__(self, embedder: Embedder, nli: NliChecker | None = None):
        self.embedder = embedder
        self.nli = nli

    # ------------------------------------------------------------------
    def evaluate(self, question: str, answer: str, retrieved: list, answer_mode: str = "") -> dict:
        chunks = [{"rank": _get(c, "rank"), "filename": _get(c, "filename"), "text": _get(c, "text"),
                   "score": float(_get(c, "score"))} for c in retrieved]
        ranks = {c["rank"] for c in chunks}
        evidence = [Evidence(c["rank"], c["filename"], s) for c in chunks for s in split_sentences(c["text"])]
        ctx_text = " ".join(c["text"] for c in chunks)
        ctx_stems = _stems(content_words(ctx_text))
        ctx_numbers = _nums(ctx_text)
        ctx_lower = ctx_text.lower()

        abstained = answer_mode in ("fallback", "refusal") or any(m in answer.lower() for m in ABSTENTION_MARKERS)

        q_vec = self.embedder.encode([question])[0]
        ev_vecs = self.embedder.encode([e.sentence for e in evidence]) if evidence else np.zeros((0, len(q_vec)))

        # 1. Retrieval relevance -------------------------------------------------
        chunk_scores = [c["score"] for c in chunks]
        if chunk_scores:
            calibrated = [_calib(s) for s in chunk_scores]
            retrieval_relevance = 0.5 * max(calibrated) + 0.5 * float(np.mean(calibrated))
        else:
            retrieval_relevance = 0.0

        # 6. Context sufficiency -------------------------------------------------
        q_words = content_words(question)
        kw_cov, missing_terms = keyword_coverage(question, ctx_text)
        best_sentence_sim = float((ev_vecs @ q_vec).max()) if len(evidence) else 0.0
        context_sufficiency = 0.5 * kw_cov + 0.5 * _calib(best_sentence_sim)

        # Claims ------------------------------------------------------------------
        claims: list[ClaimResult] = []
        if not abstained:
            raw_claims = [s for s in split_sentences(answer) if len(strip_citations(s).split()) >= 3]
            claims = self._score_claims(raw_claims, evidence, ev_vecs, ranks, ctx_stems, ctx_numbers, ctx_lower)

        n = len(claims)
        supported = sum(c.supported for c in claims)
        cited_ok = sum(c.citation_status == "correct" for c in claims)
        contradictions = sum(c.contradiction for c in claims)
        evidence_coverage = supported / n if n else 1.0
        citation_coverage = cited_ok / n if n else 1.0
        factual_consistency = 1.0 - contradictions / n if n else 1.0

        # 7. Answer relevance -----------------------------------------------------
        # Does the answer address the question? Similarity of question and answer plus an
        # answer-type check ("how many/long/when" questions need a number or time expression).
        if abstained or not claims:
            answer_relevance, type_ok, qa_sim = 1.0, True, None
        else:
            ans_text = " ".join(c.text for c in claims)
            qa_sim = float(self.embedder.encode([ans_text])[0] @ q_vec)
            type_ok = (not expects_quantity(question)) or has_quantity(ans_text)
            answer_relevance = 0.6 * _calib(qa_sim) + 0.4 * (1.0 if type_ok else 0.0)

        unsupported = [c for c in claims if not c.supported]
        hallucination = {
            "unsupported_claim_count": len(unsupported),
            "unsupported_claims": [c.text for c in unsupported],
            "unsupported_numbers": sorted({x for c in claims for x in c.unsupported_numbers}),
            "unsupported_entities": sorted({x for c in claims for x in c.unsupported_entities}),
            "contradiction_count": contradictions,
            "hallucination_rate": round(len(unsupported) / n, 4) if n else 0.0,
        }

        scores = {
            "retrieval_relevance": round(retrieval_relevance, 4),
            "evidence_coverage": round(evidence_coverage, 4),
            "citation_coverage": round(citation_coverage, 4),
            "factual_consistency": round(factual_consistency, 4),
            "context_sufficiency": round(context_sufficiency, 4),
            "answer_relevance": round(answer_relevance, 4),
        }
        overall = sum(WEIGHTS[k] * scores[k] for k in WEIGHTS)
        # A contradicted claim is a hard failure: cap the overall score.
        if contradictions:
            overall = min(overall, 0.5)

        return {
            "scores": scores,
            "overall_score": round(overall, 4),
            "abstained": abstained,
            "num_claims": n,
            "claims": [c.__dict__ for c in claims],
            "hallucination": hallucination,
            "retrieval_detail": {
                "chunk_scores": [round(s, 4) for s in chunk_scores],
                "best_sentence_similarity": round(best_sentence_sim, 4),
                "question_terms": sorted(q_words),
                "missing_question_terms": missing_terms,
                "keyword_coverage": round(kw_cov, 4),
                "question_answer_similarity": round(qa_sim, 4) if qa_sim is not None else None,
                "expects_quantity": expects_quantity(question),
                "answer_type_match": type_ok,
            },
            "contradiction_method": "nli+numeric" if self.nli else "heuristic (numeric + negation)",
            "features": self.features(scores, hallucination, n),
        }

    @staticmethod
    def features(scores: dict, hallucination: dict, num_claims: int) -> dict:
        """Feature vector used by the ML reliability classifier."""
        return {
            "retrieval_relevance": scores["retrieval_relevance"],
            "evidence_coverage": scores["evidence_coverage"],
            "citation_coverage": scores["citation_coverage"],
            "factual_consistency": scores["factual_consistency"],
            "context_sufficiency": scores["context_sufficiency"],
            "answer_relevance": scores["answer_relevance"],
            "contradiction_count": hallucination["contradiction_count"],
            "unsupported_claim_count": hallucination["unsupported_claim_count"],
            "unsupported_number_count": len(hallucination["unsupported_numbers"]),
        }

    # ------------------------------------------------------------------
    def _score_claims(self, raw_claims, evidence, ev_vecs, ranks, ctx_stems, ctx_numbers, ctx_lower):
        if not raw_claims:
            return []
        texts = [strip_citations(c) for c in raw_claims]
        c_vecs = self.embedder.encode(texts)
        sim = c_vecs @ ev_vecs.T if len(evidence) else np.zeros((len(texts), 0))
        results: list[ClaimResult] = []
        nli_pairs, nli_index = [], []

        for i, (raw, text) in enumerate(zip(raw_claims, texts)):
            words = content_words(text)
            lex = _lex_coverage(words, ctx_stems)
            if sim.shape[1]:
                j = int(sim[i].argmax())
                sem = float(sim[i, j])
                best = evidence[j]
            else:
                j, sem, best = -1, 0.0, None
            support = SEM_WEIGHT * sem + LEX_WEIGHT * lex
            bad_nums = sorted(_nums(text) - ctx_numbers)
            bad_entities = self._unsupported_entities(text, ctx_lower)
            supported = support >= SUPPORT_THRESHOLD and not bad_nums

            cits = extract_citations(raw)
            valid = [c for c in cits if c in ranks]
            if not cits:
                cit_status = "missing"
            elif not valid:
                cit_status = "invalid"
            else:
                idx = [k for k, e in enumerate(evidence) if e.rank in valid]
                cited_sem = float(sim[i, idx].max()) if idx else 0.0
                cited_stems = _stems(content_words(" ".join(evidence[k].sentence for k in idx)))
                cited_support = SEM_WEIGHT * cited_sem + LEX_WEIGHT * _lex_coverage(words, cited_stems)
                cit_status = "correct" if (cited_support >= SUPPORT_THRESHOLD and not bad_nums) else "unsupported_by_cited"

            cr = ClaimResult(
                text=text, citations=cits, support_score=round(support, 4), semantic_similarity=round(sem, 4),
                lexical_coverage=round(lex, 4), supported=supported,
                best_evidence={"rank": best.rank, "filename": best.filename, "sentence": best.sentence} if best else None,
                citation_status=cit_status, unsupported_numbers=bad_nums, unsupported_entities=bad_entities,
            )
            # Contradiction checks against the 2 most similar evidence sentences.
            top = list(np.argsort(-sim[i])[:2]) if sim.shape[1] else []
            for k in top:
                reason = self._numeric_or_negation_conflict(text, evidence[k].sentence, float(sim[i, k]),
                                                            ctx_numbers, use_negation=self.nli is None)
                if reason:
                    cr.contradiction, cr.contradiction_reason = True, reason
                    cr.best_evidence = {"rank": evidence[k].rank, "filename": evidence[k].filename,
                                        "sentence": evidence[k].sentence}
                    break
            if self.nli is not None and top and not cr.contradiction:
                for k in top:
                    if sim[i, k] >= 0.35:
                        nli_pairs.append((evidence[k].sentence, text))
                        nli_index.append((len(results), k))
            results.append(cr)

        if nli_pairs:
            # Group NLI outputs per claim. A claim is contradicted only if some evidence
            # contradicts it AND no evidence sentence entails it.
            per_claim: dict[int, list[tuple[int, dict]]] = {}
            for (ci, k), probs in zip(nli_index, self.nli.predict(nli_pairs)):
                per_claim.setdefault(ci, []).append((k, probs))
            for ci, outs in per_claim.items():
                cr = results[ci]
                max_ent = max(p["entailment"] for _, p in outs)
                k, worst = max(outs, key=lambda o: o[1]["contradiction"])
                cr.nli = {"max_entailment": round(max_ent, 4), "max_contradiction": round(worst["contradiction"], 4)}
                if (worst["contradiction"] >= NLI_CONTRADICTION_THRESHOLD and max_ent < 0.5
                        and worst["contradiction"] > worst["entailment"]):
                    cr.contradiction = True
                    cr.contradiction_reason = (f"NLI model judged the claim to contradict the evidence "
                                               f"(contradiction={worst['contradiction']:.2f}, best entailment "
                                               f"={max_ent:.2f}).")
                    cr.best_evidence = {"rank": evidence[k].rank, "filename": evidence[k].filename,
                                        "sentence": evidence[k].sentence}
        for cr in results:
            if cr.contradiction:
                cr.supported = False
                if cr.citation_status == "correct":
                    cr.citation_status = "unsupported_by_cited"
        return results

    @staticmethod
    def _numeric_or_negation_conflict(claim: str, ev: str, sem: float, ctx_numbers: set[str],
                                      use_negation: bool) -> str:
        cw = content_words(claim) - set(numbers(claim)) - {_norm_num(n) for n in numbers(claim)}
        ew = content_words(ev)
        if not cw:
            return ""
        overlap = len(_stems(cw) & _stems(ew)) / len(_stems(cw))
        if sem < 0.45 and overlap < 0.5:
            return ""  # not about the same thing
        c_nums, e_nums = _nums(claim), _nums(ev)
        if c_nums and e_nums and not (c_nums & e_nums) and not c_nums <= ctx_numbers:
            return (f"Numeric mismatch: claim states {sorted(c_nums)} but the most similar evidence "
                    f"states {sorted(e_nums)}.")
        if use_negation and overlap >= 0.6:
            c_neg = bool(set(claim.lower().split()) & NEGATIONS)
            e_neg = bool(set(ev.lower().split()) & NEGATIONS)
            if c_neg != e_neg:
                return "Negation mismatch: the claim and the most similar evidence disagree on negation."
        return ""

    @staticmethod
    def _unsupported_entities(text: str, ctx_lower: str) -> list[str]:
        toks = text.split()
        out = []
        for i, t in enumerate(toks):
            w = t.strip(".,;:!?()[]\"'")
            if i > 0 and len(w) > 2 and w[0].isupper() and w.lower() not in ctx_lower:
                out.append(w)
        return out
