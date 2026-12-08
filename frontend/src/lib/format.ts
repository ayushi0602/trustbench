import type { ScoreKey } from "./api";

export const SCORE_LABELS: Record<ScoreKey, string> = {
  retrieval_relevance: "Retrieval relevance",
  evidence_coverage: "Evidence coverage",
  citation_coverage: "Citation coverage",
  factual_consistency: "Factual consistency",
  context_sufficiency: "Context sufficiency",
  answer_relevance: "Answer relevance",
};

export const SCORE_HELP: Record<ScoreKey, string> = {
  retrieval_relevance: "How similar the retrieved chunks are to the question (rescaled cosine similarity, max & mean).",
  evidence_coverage: "Share of answer claims supported by a retrieved sentence (semantic + lexical support, numbers must match).",
  citation_coverage: "Share of claims whose [n] citation points to a chunk that actually supports the claim.",
  factual_consistency: "1 − share of claims contradicting the evidence (NLI model + numeric mismatch checks).",
  context_sufficiency: "Whether the retrieved context covers the question: keyword coverage + best sentence similarity.",
  answer_relevance: "Whether the answer addresses the question: question–answer similarity + answer-type check (e.g. 'how many' needs a number).",
};

export const SCORE_KEYS = Object.keys(SCORE_LABELS) as ScoreKey[];

export const pct = (v: number | null | undefined, digits = 0) =>
  v === null || v === undefined ? "—" : `${(v * 100).toFixed(digits)}%`;

export const fmtDate = (s: string | null | undefined) => {
  if (!s) return "—";
  const d = new Date(s.replace(" ", "T") + (s.includes("Z") || s.includes("+") ? "" : "Z"));
  return isNaN(d.getTime()) ? s : d.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
};

export const bytes = (n: number) => (n < 1024 ? `${n} B` : n < 1048576 ? `${(n / 1024).toFixed(1)} KB` : `${(n / 1048576).toFixed(1)} MB`);

export const scoreColor = (v: number) => (v >= 0.75 ? "bg-emerald-500" : v >= 0.5 ? "bg-amber-400" : "bg-rose-500");
export const scoreText = (v: number) => (v >= 0.75 ? "text-emerald-700" : v >= 0.5 ? "text-amber-700" : "text-rose-700");

export const LABEL_COLORS: Record<string, string> = {
  Reliable: "#10b981",
  "Needs Review": "#f59e0b",
  Unreliable: "#e11d48",
};
export const FAILURE_COLORS: Record<string, string> = {
  "Retrieval Failure": "#6366f1",
  "Evidence Failure": "#0ea5e9",
  "Generation Failure": "#e11d48",
  "Citation Failure": "#f59e0b",
};
