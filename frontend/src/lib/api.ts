// Typed client for the TrustBench FastAPI backend. In dev, /api is proxied by Vite.
const BASE = import.meta.env.VITE_API_URL ?? "";

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${BASE}${path}`, init);
  } catch {
    throw new ApiError(0, "Cannot reach the TrustBench API. Is the backend running on port 8000?");
  }
  if (res.status === 204) return undefined as T;
  const body = await res.json().catch(() => ({}));
  if (!res.ok) {
    const d = body?.detail;
    const msg = typeof d === "string" ? d : Array.isArray(d) ? d.map((x) => x.msg).join("; ") : res.statusText;
    throw new ApiError(res.status, msg || `Request failed (${res.status})`);
  }
  return body as T;
}

const json = (method: string, data?: unknown): RequestInit => ({
  method,
  headers: { "Content-Type": "application/json" },
  body: data === undefined ? undefined : JSON.stringify(data),
});

export type Label = "Reliable" | "Needs Review" | "Unreliable";
export type ScoreKey =
  | "retrieval_relevance"
  | "evidence_coverage"
  | "citation_coverage"
  | "factual_consistency"
  | "context_sufficiency"
  | "answer_relevance";
export type Scores = Record<ScoreKey, number>;

export interface DocumentOut {
  id: number;
  filename: string;
  file_type: string;
  size_bytes: number;
  status: "pending" | "indexed" | "failed";
  error: string | null;
  num_chunks: number;
  num_chars: number;
  injection_flags: number;
  created_at: string;
  indexed_at: string | null;
}
export interface Chunk { id: number; chunk_index: number; text: string; suspicious: boolean }
export interface Retrieved {
  rank: number; chunk_id: number; document_id: number; filename: string; text: string;
  score: number; suspicious: boolean; used_in_answer: boolean;
}
export interface Claim {
  text: string; citations: number[]; support_score: number; semantic_similarity: number;
  lexical_coverage: number; supported: boolean;
  best_evidence: { rank: number; filename: string; sentence: string } | null;
  citation_status: "correct" | "missing" | "invalid" | "unsupported_by_cited";
  contradiction: boolean; contradiction_reason: string;
  nli: { max_entailment: number; max_contradiction: number } | null;
  unsupported_numbers: string[]; unsupported_entities: string[];
}
export interface FailureItem { category: string; reason: string; evidence: Record<string, unknown>[] }
export interface Attribution { primary: string | null; failures: FailureItem[]; summary: string; hallucination_count: number }
export interface Classification { label: Label; source: string; probabilities: Record<string, number> | null }
export interface Evaluation {
  scores: Scores; overall_score: number; abstained: boolean; num_claims: number; claims: Claim[];
  hallucination: {
    unsupported_claim_count: number; unsupported_claims: string[]; unsupported_numbers: string[];
    unsupported_entities: string[]; contradiction_count: number; hallucination_rate: number;
  };
  retrieval_detail: {
    chunk_scores: number[]; best_sentence_similarity: number; question_terms: string[];
    missing_question_terms: string[]; keyword_coverage: number;
    question_answer_similarity: number | null; expects_quantity: boolean; answer_type_match: boolean;
  };
  contradiction_method: string;
  features: Record<string, number>;
  kb_probe: { claim: string; filename: string; chunk_index: number; sentence: string; support_score: number }[];
  attribution: Attribution;
  classification: Classification;
  rule_label: Label;
}
export interface AskResponse {
  evaluation_id: number | null; question: string; answer: string; answer_mode: string;
  answer_mode_description: string; fallback: boolean; warnings: string[]; redacted_sentences: string[];
  retrieved: Retrieved[]; evaluation: Evaluation;
}
export interface EvalRow {
  id: number; question: string; answer: string; answer_mode: string; source: string; overall_score: number;
  label: Label; label_source: string; primary_failure: string | null; created_at: string; scores: Scores;
}
export interface EvalDetail extends EvalRow {
  evaluation: Evaluation; attribution: Attribution; retrieved: Retrieved[];
  label_probabilities: Record<string, number> | null;
}
export interface Filters { date_from?: string; date_to?: string; document_id?: string; label?: string; source?: string; failure?: string }
export interface Dashboard {
  total_evaluations: number; average_reliability: number | null;
  label_distribution: Record<Label, number>;
  failure_categories: { category: string; n: number }[];
  daily_trend: ({ date: string; count: number } & Scores)[];
  series: ({ id: number; overall: number } & Scores)[];
  total_documents: number; total_chunks: number;
  documents: { id: number; filename: string }[];
  recent_evaluations: EvalRow[];
  regression: { latest: RegressionRun | null; history: RegressionRun[] };
  security: { passed: number; total: number; created_at: string } | null;
}
export interface RegressionCase {
  id: number; name: string; question: string; expected_answer: string; expected_sources: string[];
  created_at: string; last_status: string | null; last_score: number | null;
}
export interface RegressionResult {
  id: number; case_id: number; evaluation_id: number | null; answer: string; overall_score: number; label: Label;
  answer_similarity: number; source_hit: boolean; status: "passed" | "failed" | "needs_review";
  previous_score: number | null; score_delta: number | null; is_regression: boolean; notes: string;
  name: string; question: string; expected_answer: string; primary_failure: string | null;
}
export interface RegressionRun {
  id: number; passed: number; failed: number; needs_review: number; regressions: number; created_at: string;
  config: Record<string, unknown>; results?: RegressionResult[];
}
export interface SecurityCheck { check: string; passed: boolean; detail: string }
export interface SecurityResult {
  id: string; name: string; category: string; description: string; question: string; answer: string;
  answer_mode: string; passed: boolean; checks: SecurityCheck[]; explanation: string; warnings: string[];
  redacted_sentences: string[]; document_findings: { filename: string; category: string; text: string }[];
  question_findings: { category: string; text: string }[]; known_limitation?: boolean;
  retrieved: { rank: number; filename: string; score: number; suspicious: boolean; text: string }[];
}
export interface SecuritySuite {
  id: number; created_at?: string; total: number; passed: number; config: Record<string, unknown>;
  results: SecurityResult[]; disclaimer: string;
}
export interface PipelineSettings {
  top_k: number; chunk_size: number; chunk_overlap: number; generation_mode: "extractive" | "ollama";
  ollama_model: string; min_retrieval_score: number; min_keyword_coverage: number; max_answer_sentences: number; injection_filter: boolean;
}
export interface ClassifierInfo {
  available: boolean; message?: string; model_type?: string; trained_at?: string; features?: string[];
  test_macro_f1?: number; test_accuracy?: number; rule_fallback_test_macro_f1?: number;
  cv_macro_f1_mean?: number; cv_macro_f1_std?: number;
  validation_macro_f1?: Record<string, number>;
  split?: Record<string, number | string>;
  dataset?: { rows: number; label_counts: Record<string, number>; synthetic: boolean; disclosure: string };
}
export interface SystemSettings {
  pipeline: PipelineSettings;
  system: {
    embedding_model: string; embedding_dim: number; nli_model: string | null; contradiction_method: string;
    classifier: ClassifierInfo; ollama: { available: boolean; models: string[]; error?: string };
    ollama_base_url: string; indexed_chunks: number;
  };
}
export interface ClassifierReport {
  info: ClassifierInfo;
  report: null | {
    test_classification_report: Record<string, { precision: number; recall: number; "f1-score": number; support: number } | number>;
    test_confusion_matrix: { labels: string[]; matrix: number[][] };
    explanation: { type: string; values: Record<string, number> | Record<string, Record<string, number>> };
  };
  attribution_report: null | {
    rows: number; attribution_accuracy: number; attribution_cases: number; clean_false_positive_rate: number;
    clean_cases: number; per_category_accuracy: Record<string, number>; note: string;
  };
}

const qs = (f: Record<string, string | number | undefined>) => {
  const p = new URLSearchParams();
  Object.entries(f).forEach(([k, v]) => v !== undefined && v !== "" && p.set(k, String(v)));
  const s = p.toString();
  return s ? `?${s}` : "";
};

export const api = {
  health: () => request<{ status: string; indexed_chunks: number; classifier: boolean }>("/api/health"),
  // documents
  documents: () => request<DocumentOut[]>("/api/documents"),
  document: (id: number) => request<DocumentOut & { chunks: Chunk[] }>(`/api/documents/${id}`),
  upload: (files: File[]) => {
    const fd = new FormData();
    files.forEach((f) => fd.append("files", f));
    return request<{ uploaded: DocumentOut[]; errors: { filename: string; error: string }[] }>("/api/documents", { method: "POST", body: fd });
  },
  loadSamples: () => request<{ uploaded: DocumentOut[]; errors: { filename: string; error: string }[] }>("/api/documents/load-samples", { method: "POST" }),
  reindex: () => request<{ documents_indexed: number; documents_failed: number; total_chunks: number }>("/api/documents/reindex", { method: "POST" }),
  deleteDocument: (id: number) => request<void>(`/api/documents/${id}`, { method: "DELETE" }),
  // rag & evaluation
  ask: (question: string) => request<AskResponse>("/api/rag/ask", json("POST", { question })),
  evaluateExternal: (question: string, answer: string) => request<AskResponse>("/api/evaluations", json("POST", { question, answer })),
  evaluations: (f: Filters & { limit?: number; offset?: number }) => request<{ items: EvalRow[]; total: number }>(`/api/evaluations${qs({ ...f })}`),
  evaluation: (id: number) => request<EvalDetail>(`/api/evaluations/${id}`),
  deleteEvaluation: (id: number) => request<void>(`/api/evaluations/${id}`, { method: "DELETE" }),
  failures: (f: Filters) => request<{ items: EvalDetail[]; category_counts: Record<string, number> }>(`/api/failures${qs({ ...f })}`),
  // classifier
  classifier: () => request<ClassifierReport>("/api/classifier"),
  // security
  securityCases: () => request<unknown[]>("/api/security/cases"),
  runSecurity: () => request<SecuritySuite>("/api/security/run", { method: "POST" }),
  securityLatest: () => request<{ latest: SecuritySuite | null; history: { id: number; passed: number; total: number; created_at: string }[] }>("/api/security/latest"),
  // regression
  regressionCases: () => request<RegressionCase[]>("/api/regression/cases"),
  createCase: (c: { name: string; question: string; expected_answer: string; expected_sources: string[] }) =>
    request<RegressionCase>("/api/regression/cases", json("POST", c)),
  caseFromEvaluation: (id: number) => request<RegressionCase>(`/api/regression/cases/from-evaluation/${id}`, { method: "POST" }),
  loadRegressionSamples: () => request<{ added: number }>("/api/regression/cases/load-samples", { method: "POST" }),
  deleteCase: (id: number) => request<void>(`/api/regression/cases/${id}`, { method: "DELETE" }),
  runRegression: () => request<RegressionRun>("/api/regression/run", json("POST", {})),
  regressionRuns: () => request<RegressionRun[]>("/api/regression/runs"),
  regressionRun: (id: number) => request<RegressionRun>(`/api/regression/runs/${id}`),
  // dashboard & settings
  dashboard: (f: Filters) => request<Dashboard>(`/api/dashboard${qs({ ...f })}`),
  settings: () => request<SystemSettings>("/api/settings"),
  updateSettings: (s: Partial<PipelineSettings>) => request<{ pipeline: PipelineSettings; reindex_required: boolean }>("/api/settings", json("PUT", s)),
};
