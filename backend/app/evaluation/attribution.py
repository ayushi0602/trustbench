"""Failure attribution: explain WHERE in the RAG pipeline a response went wrong.

Transparent rule-based decision procedure over the evaluation output:

1. Retrieval Failure  - the retrieved context does not cover the question
                        (context_sufficiency < 0.45), OR a knowledge-base probe
                        finds a chunk that supports an unsupported claim but was
                        not retrieved (direct evidence the retriever missed it).
2. Generation Failure - the answer contradicts the evidence, OR it contains
                        unsupported claims although the context was sufficient
                        (context_sufficiency >= 0.80).
3. Evidence Failure   - the context was only partially relevant
                        (0.45 <= sufficiency < 0.80) and the answer contains
                        claims the retrieved evidence does not support.
   An answer whose claims are supported but which does not address the question
   (answer_relevance < 0.70) is a Generation Failure when the context was sufficient
   (the generator picked the wrong content) and an Evidence Failure otherwise.
4. Citation Failure   - claims are mostly supported but citations are missing,
                        point to non-existent sources, or point to sources that
                        do not support the claim.

Several categories can be detected at once; the primary category follows the
priority order above (an upstream failure explains downstream symptoms).
"""

RETRIEVAL = "Retrieval Failure"
EVIDENCE = "Evidence Failure"
GENERATION = "Generation Failure"
CITATION = "Citation Failure"
CATEGORIES = [RETRIEVAL, EVIDENCE, GENERATION, CITATION]

SUFFICIENCY_LOW = 0.45
SUFFICIENCY_HIGH = 0.80
COVERAGE_OK = 0.67
CITATION_OK = 0.67
RELEVANCE_OK = 0.70


def attribute_failures(ev: dict, kb_probe: list[dict] | None = None) -> dict:
    """kb_probe: unsupported claims for which supporting chunks exist elsewhere in the KB."""
    kb_probe = kb_probe or []
    probed_claims = {p["claim"] for p in kb_probe}
    s = ev["scores"]
    hall = ev["hallucination"]
    claims = ev["claims"]
    rd = ev["retrieval_detail"]
    found: list[dict] = []

    unsupported = [c for c in claims if not c["supported"]]
    contradicted = [c for c in claims if c["contradiction"]]

    if s["context_sufficiency"] < SUFFICIENCY_LOW and (unsupported or ev["abstained"] or not claims):
        found.append({
            "category": RETRIEVAL,
            "reason": (f"Retrieved context covers the question poorly (context sufficiency "
                       f"{s['context_sufficiency']:.2f} < {SUFFICIENCY_LOW}). "
                       + (f"Question terms missing from context: {', '.join(rd['missing_question_terms'][:6])}. "
                          if rd["missing_question_terms"] else "")
                       + f"Best chunk similarity {max(rd['chunk_scores'] or [0]):.2f}."),
            "evidence": [{"type": "chunk_scores", "value": rd["chunk_scores"]},
                         {"type": "missing_terms", "value": rd["missing_question_terms"]}],
        })
    elif kb_probe:
        found.append({
            "category": RETRIEVAL,
            "reason": (f"{len(kb_probe)} unsupported claim(s) are supported by knowledge-base chunks that were "
                       f"NOT retrieved (e.g. {kb_probe[0]['filename']}, chunk {kb_probe[0]['chunk_index']}). "
                       f"The retriever missed relevant evidence."),
            "evidence": [{"type": "kb_probe", **p} for p in kb_probe],
        })

    if contradicted:
        found.append({
            "category": GENERATION,
            "reason": f"{len(contradicted)} claim(s) contradict the retrieved evidence.",
            "evidence": [{"type": "contradiction", "claim": c["text"], "detail": c["contradiction_reason"],
                          "source": c["best_evidence"]} for c in contradicted],
        })

    non_contra_unsupported = [c for c in unsupported if not c["contradiction"] and c["text"] not in probed_claims]
    if non_contra_unsupported and not any(f["category"] == RETRIEVAL for f in found):
        detail = [{"type": "unsupported_claim", "claim": c["text"], "support_score": c["support_score"],
                   "unsupported_numbers": c["unsupported_numbers"], "closest_evidence": c["best_evidence"]}
                  for c in non_contra_unsupported]
        if s["context_sufficiency"] >= SUFFICIENCY_HIGH:
            if not any(f["category"] == GENERATION for f in found):
                found.append({
                    "category": GENERATION,
                    "reason": (f"Context appears sufficient (sufficiency {s['context_sufficiency']:.2f}) but "
                               f"{len(non_contra_unsupported)} claim(s) are not supported by it: the generator "
                               f"introduced information."),
                    "evidence": detail,
                })
            else:
                found[-1]["evidence"].extend(detail)
        else:
            found.append({
                "category": EVIDENCE,
                "reason": (f"Retrieved chunks are only partially relevant (sufficiency "
                           f"{s['context_sufficiency']:.2f}) and do not support {len(non_contra_unsupported)} "
                           f"claim(s); the retrieved evidence was inadequate for the answer given."),
                "evidence": detail,
            })

    if (claims and s.get("answer_relevance", 1.0) < RELEVANCE_OK
            and not any(f["category"] in (RETRIEVAL, GENERATION, EVIDENCE) for f in found)):
        why = (f"The answer does not address the question (answer relevance {s['answer_relevance']:.2f}"
               + ("; the question asks for a quantity/time but the answer contains none" if not rd.get("answer_type_match", True) else "")
               + "). ")
        if s["context_sufficiency"] >= SUFFICIENCY_HIGH:
            found.append({"category": GENERATION, "reason": why + "The context looked sufficient, so the generator selected "
                          "the wrong content.", "evidence": [{"type": "answer_relevance", "value": s["answer_relevance"],
                                                                "similarity": rd.get("question_answer_similarity")}]})
        else:
            found.append({"category": EVIDENCE, "reason": why + "The retrieved evidence does not appear to contain the "
                          "answer; the response restates loosely related content.",
                          "evidence": [{"type": "answer_relevance", "value": s["answer_relevance"],
                                        "similarity": rd.get("question_answer_similarity")},
                                       {"type": "missing_terms", "value": rd["missing_question_terms"]}]})

    bad_cits = [c for c in claims if c["citation_status"] != "correct" and c["supported"]]
    invalid = [c for c in claims if c["citation_status"] == "invalid"]
    if claims and (s["citation_coverage"] < CITATION_OK and s["evidence_coverage"] >= COVERAGE_OK or invalid):
        found.append({
            "category": CITATION,
            "reason": (f"Citation coverage is {s['citation_coverage']:.2f}: "
                       f"{sum(c['citation_status'] == 'missing' for c in claims)} claim(s) without citation, "
                       f"{len(invalid)} with invalid source numbers, "
                       f"{sum(c['citation_status'] == 'unsupported_by_cited' for c in claims)} citing a source "
                       f"that does not support them."),
            "evidence": [{"type": "citation", "claim": c["text"], "status": c["citation_status"],
                          "citations": c["citations"], "supporting_source": c["best_evidence"]}
                         for c in (bad_cits or invalid)],
        })

    if ev["abstained"] and s["context_sufficiency"] >= SUFFICIENCY_HIGH:
        found.append({
            "category": GENERATION,
            "reason": ("The system abstained although the retrieved context appears to contain relevant "
                       "information (possible missed answer)."),
            "evidence": [{"type": "best_sentence_similarity", "value": rd["best_sentence_similarity"]}],
        })

    order = {c: i for i, c in enumerate(CATEGORIES)}
    # Contradictions are the most severe generation problem; rank them before Evidence.
    def prio(f):
        if f["category"] == GENERATION and contradicted:
            return 0.5
        return order[f["category"]]

    found.sort(key=prio)
    primary = found[0]["category"] if found else None
    return {
        "primary": primary,
        "failures": found,
        "summary": found[0]["reason"] if found else "No failure detected by the attribution rules.",
        "hallucination_count": hall["unsupported_claim_count"],
    }
