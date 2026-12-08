"""Evaluation service: metrics -> KB probe -> failure attribution -> reliability label."""
from app.core.text import content_words, split_sentences
from app.evaluation.attribution import SUFFICIENCY_HIGH, attribute_failures
from app.evaluation.metrics import LEX_WEIGHT, SEM_WEIGHT, SUPPORT_THRESHOLD, Evaluator, _lex_coverage, _stems
from app.ml.classifier import ReliabilityClassifier, rule_label
from app.rag.knowledge_base import KnowledgeBase

MAX_PROBED_CLAIMS = 5


class EvaluationService:
    def __init__(self, evaluator: Evaluator, classifier: ReliabilityClassifier):
        self.evaluator = evaluator
        self.classifier = classifier

    def probe_kb(self, ev: dict, retrieved: list, kb: KnowledgeBase | None) -> list[dict]:
        """For unsupported claims, look for supporting chunks that were NOT retrieved."""
        if kb is None:
            return []
        retrieved_ids = {(c["chunk_id"] if isinstance(c, dict) else c.chunk_id) for c in retrieved}
        out = []
        claims = [c for c in ev["claims"] if not c["supported"] and not c["contradiction"]][:MAX_PROBED_CLAIMS]
        for c in claims:
            hits = [h for h in kb.search(c["text"], 5) if h.record.chunk_id not in retrieved_ids]
            if not hits:
                continue
            emb = self.evaluator.embedder
            cv = emb.encode([c["text"]])[0]
            best = None
            for h in hits:
                sents = split_sentences(h.record.text)
                if not sents:
                    continue
                sims = emb.encode(sents) @ cv
                j = int(sims.argmax())
                lex = _lex_coverage(content_words(c["text"]), _stems(content_words(h.record.text)))
                support = SEM_WEIGHT * float(sims[j]) + LEX_WEIGHT * lex
                if best is None or support > best["support_score"]:
                    best = {"claim": c["text"], "filename": h.record.filename, "chunk_id": h.record.chunk_id,
                            "chunk_index": h.record.chunk_index, "sentence": sents[j],
                            "support_score": round(support, 4)}
            if best and best["support_score"] >= SUPPORT_THRESHOLD:
                out.append(best)
        return out

    def evaluate(self, question: str, answer: str, retrieved: list, answer_mode: str = "",
                 kb: KnowledgeBase | None = None) -> dict:
        ev = self.evaluator.evaluate(question, answer, retrieved, answer_mode)
        probe = self.probe_kb(ev, retrieved, kb)
        attribution = attribute_failures(ev, probe)
        if ev["abstained"]:
            # Abstentions make no claims, so the classifier's features are uninformative.
            # Correct abstention (context insufficient) is Reliable; a missed answer needs review.
            label = "Reliable" if ev["scores"]["context_sufficiency"] < SUFFICIENCY_HIGH else "Needs Review"
            cls = {"label": label, "source": "abstention_rule", "probabilities": None}
        else:
            cls = self.classifier.predict(ev["features"], ev["overall_score"])
        ev["kb_probe"] = probe
        ev["attribution"] = attribution
        ev["classification"] = cls
        ev["rule_label"] = rule_label(ev["features"], ev["overall_score"])
        return ev
