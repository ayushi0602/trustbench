import { AlertTriangle, CheckCircle2, CircleSlash, FileText, Link2, Search, XCircle } from "lucide-react";
import type { Claim, Evaluation, Retrieved } from "../lib/api";
import { SCORE_HELP, SCORE_KEYS, SCORE_LABELS, pct, scoreText } from "../lib/format";
import { Card, FailurePill, LabelBadge, Notice, Pill, ScoreBar } from "./ui";

export function ReliabilitySummary({ ev }: { ev: Evaluation }) {
  const c = ev.classification;
  return (
    <Card title="Reliability assessment" subtitle="Heuristic scores — not calibrated probabilities">
      <div className="flex flex-wrap items-center gap-4">
        <div>
          <p className="text-xs text-slate-500">Overall score</p>
          <p className={`text-3xl font-semibold tabular-nums ${scoreText(ev.overall_score)}`}>{pct(ev.overall_score)}</p>
        </div>
        <div className="h-10 w-px bg-slate-200" />
        <div>
          <p className="mb-1 text-xs text-slate-500">Classification</p>
          <LabelBadge label={c.label} size="md" />
          <p className="mt-1 text-[11px] text-slate-500">
            {c.source === "ml_classifier" ? "ML classifier" : c.source === "abstention_rule" ? "Abstention rule" : "Rule fallback"}
            {ev.rule_label && c.source === "ml_classifier" && ev.rule_label !== c.label && <> · rules say <b>{ev.rule_label}</b></>}
          </p>
        </div>
        <div className="h-10 w-px bg-slate-200" />
        <div>
          <p className="mb-1 text-xs text-slate-500">Primary failure</p>
          <FailurePill category={ev.attribution.primary} />
        </div>
      </div>
      {c.probabilities && (
        <div className="mt-4 flex h-2 overflow-hidden rounded-full bg-slate-100" title="Classifier probabilities">
          {(["Reliable", "Needs Review", "Unreliable"] as const).map((l) => (
            <div key={l} style={{ width: `${(c.probabilities![l] ?? 0) * 100}%` }}
              className={l === "Reliable" ? "bg-emerald-500" : l === "Needs Review" ? "bg-amber-400" : "bg-rose-500"} />
          ))}
        </div>
      )}
      {c.probabilities && (
        <div className="mt-1.5 flex gap-3 text-[11px] text-slate-500">
          {Object.entries(c.probabilities).map(([k, v]) => <span key={k}>{k}: {pct(v)}</span>)}
        </div>
      )}
      <div className="mt-5 grid gap-3 sm:grid-cols-2">
        {SCORE_KEYS.map((k) => <ScoreBar key={k} label={SCORE_LABELS[k]} value={ev.scores[k]} help={SCORE_HELP[k]} />)}
      </div>
      {ev.abstained && (
        <div className="mt-4"><Notice>The system abstained (no factual claims were made), so evidence, citation and consistency scores are trivially 100%.</Notice></div>
      )}
    </Card>
  );
}

export function AttributionCard({ ev }: { ev: Evaluation }) {
  const a = ev.attribution;
  return (
    <Card title="Failure attribution" subtitle="Where in the pipeline the response went wrong, and why">
      {a.failures.length === 0 ? (
        <div className="flex items-center gap-2 text-sm text-emerald-700"><CheckCircle2 className="h-4 w-4" /> {a.summary}</div>
      ) : (
        <div className="space-y-3">
          {a.failures.map((f, i) => (
            <div key={i} className="rounded-lg border border-slate-200 p-3">
              <div className="flex items-center gap-2">
                <FailurePill category={f.category} />
                {i === 0 && <span className="text-[11px] font-medium uppercase tracking-wide text-slate-400">primary</span>}
              </div>
              <p className="mt-2 text-sm text-slate-700">{f.reason}</p>
              <EvidenceList items={f.evidence} />
            </div>
          ))}
        </div>
      )}
    </Card>
  );
}

function EvidenceList({ items }: { items: Record<string, unknown>[] }) {
  if (!items?.length) return null;
  return (
    <ul className="mt-2 space-y-1.5">
      {items.slice(0, 6).map((e, i) => {
        const t = e.type as string;
        const src = (e.source ?? e.closest_evidence ?? e.supporting_source) as { filename: string; sentence: string; rank: number } | null | undefined;
        return (
          <li key={i} className="rounded-md bg-slate-50 px-2.5 py-2 text-xs text-slate-600">
            {t === "chunk_scores" && <>Chunk similarity scores: <b>{(e.value as number[]).map((v) => v.toFixed(2)).join(", ")}</b></>}
            {t === "missing_terms" && (e.value as string[]).length > 0 && <>Missing question terms: <b>{(e.value as string[]).join(", ")}</b></>}
            {t === "missing_terms" && (e.value as string[]).length === 0 && <>All question terms appear in the context.</>}
            {t === "answer_relevance" && <>Answer relevance: <b>{(e.value as number).toFixed(2)}</b>{e.similarity != null && <> · question–answer similarity {(e.similarity as number).toFixed(2)}</>}</>}
            {t === "best_sentence_similarity" && <>Best sentence similarity: <b>{(e.value as number).toFixed(2)}</b></>}
            {t === "kb_probe" && (
              <>Claim “{e.claim as string}” is supported by <b>{e.filename as string}</b> (chunk {e.chunk_index as number}), which was <b>not retrieved</b>: “{e.sentence as string}”</>
            )}
            {(t === "contradiction" || t === "unsupported_claim" || t === "citation") && (
              <>
                <span className="font-medium text-slate-800">“{e.claim as string}”</span>
                {t === "contradiction" && <span className="ml-1 text-rose-700">— {e.detail as string}</span>}
                {t === "unsupported_claim" && <span className="ml-1">— support {(e.support_score as number).toFixed(2)}{(e.unsupported_numbers as string[])?.length ? `, numbers not in context: ${(e.unsupported_numbers as string[]).join(", ")}` : ""}</span>}
                {t === "citation" && <span className="ml-1">— citation {String(e.status).replace(/_/g, " ")} {JSON.stringify(e.citations)}</span>}
                {src && <div className="mt-1 text-slate-500">Closest evidence [{src.rank}] {src.filename}: “{src.sentence}”</div>}
              </>
            )}
          </li>
        );
      })}
    </ul>
  );
}

const CIT_TONE: Record<Claim["citation_status"], "emerald" | "amber" | "rose"> = {
  correct: "emerald", missing: "amber", invalid: "rose", unsupported_by_cited: "rose",
};

export function ClaimsTable({ ev }: { ev: Evaluation }) {
  if (!ev.claims.length) return null;
  return (
    <Card title="Claim-level analysis" subtitle={`Each answer sentence is checked against retrieved evidence · contradiction method: ${ev.contradiction_method}`} bodyClass="overflow-x-auto">
      <table className="data">
        <thead><tr><th>Claim</th><th>Support</th><th>Citation</th><th>Consistency</th><th>Best evidence</th></tr></thead>
        <tbody>
          {ev.claims.map((c, i) => (
            <tr key={i}>
              <td className="min-w-[14rem] max-w-xs">
                <div className="flex gap-1.5">
                  {c.supported ? <CheckCircle2 className="mt-0.5 h-4 w-4 flex-none text-emerald-500" /> : <XCircle className="mt-0.5 h-4 w-4 flex-none text-rose-500" />}
                  <span className="text-slate-800">{c.text}</span>
                </div>
                {(c.unsupported_numbers.length > 0 || c.unsupported_entities.length > 0) && (
                  <div className="mt-1 flex flex-wrap gap-1 pl-5">
                    {c.unsupported_numbers.map((n) => <Pill key={n} tone="rose">number {n} not in context</Pill>)}
                    {c.unsupported_entities.map((n) => <Pill key={n} tone="amber">“{n}” not in context</Pill>)}
                  </div>
                )}
              </td>
              <td className="whitespace-nowrap tabular-nums">
                <span className={scoreText(c.support_score)}>{c.support_score.toFixed(2)}</span>
                <div className="text-[11px] text-slate-400">sem {c.semantic_similarity.toFixed(2)} · lex {c.lexical_coverage.toFixed(2)}</div>
              </td>
              <td><Pill tone={CIT_TONE[c.citation_status]}><Link2 className="h-3 w-3" />{c.citation_status.replace(/_/g, " ")}</Pill>
                {c.citations.length > 0 && <div className="mt-1 text-[11px] text-slate-400">cites {c.citations.map((n) => `[${n}]`).join(" ")}</div>}</td>
              <td className="max-w-[200px]">
                {c.contradiction ? <span className="text-xs text-rose-700"><AlertTriangle className="mr-1 inline h-3 w-3" />{c.contradiction_reason}</span>
                  : <span className="text-xs text-emerald-700">No contradiction found</span>}
                {c.nli && <div className="mt-1 text-[11px] text-slate-400">NLI entail {c.nli.max_entailment.toFixed(2)} · contra {c.nli.max_contradiction.toFixed(2)}</div>}
              </td>
              <td className="max-w-xs text-xs text-slate-500">
                {c.best_evidence ? <><span className="font-medium text-slate-600">[{c.best_evidence.rank}] {c.best_evidence.filename}</span><br />“{c.best_evidence.sentence}”</> : "—"}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </Card>
  );
}

export function HallucinationCard({ ev }: { ev: Evaluation }) {
  const h = ev.hallucination;
  const rd = ev.retrieval_detail;
  return (
    <Card title="Hallucination indicators">
      <div className="grid grid-cols-3 gap-3 text-center">
        {[["Unsupported claims", h.unsupported_claim_count], ["Contradictions", h.contradiction_count], ["Unsupported numbers", h.unsupported_numbers.length]].map(([l, v]) => (
          <div key={l as string} className="rounded-lg bg-slate-50 py-3">
            <p className={`text-xl font-semibold ${Number(v) > 0 ? "text-rose-600" : "text-navy-900"}`}>{v}</p>
            <p className="text-[11px] text-slate-500">{l}</p>
          </div>
        ))}
      </div>
      {h.unsupported_claims.length > 0 && (
        <ul className="mt-3 space-y-1">
          {h.unsupported_claims.map((c, i) => <li key={i} className="flex gap-1.5 text-xs text-slate-600"><CircleSlash className="mt-0.5 h-3 w-3 flex-none text-rose-500" />{c}</li>)}
        </ul>
      )}
      <div className="mt-4 border-t border-slate-100 pt-3 text-xs text-slate-500">
        <p>Question keyword coverage in context: <b className="text-slate-700">{pct(rd.keyword_coverage)}</b> · best sentence similarity <b className="text-slate-700">{rd.best_sentence_similarity.toFixed(2)}</b></p>
        {rd.expects_quantity && <p className="mt-1">Question expects a number/time: answer {rd.answer_type_match ? <b className="text-emerald-700">contains one</b> : <b className="text-rose-700">contains none</b>}</p>}
        {rd.missing_question_terms.length > 0 && <p className="mt-1">Terms not found in context: {rd.missing_question_terms.map((t) => <Pill key={t}>{t}</Pill>)}</p>}
        {ev.kb_probe?.length > 0 && <p className="mt-2 flex items-start gap-1 text-indigo-700"><Search className="mt-0.5 h-3 w-3" />Knowledge-base probe found {ev.kb_probe.length} unretrieved supporting chunk(s).</p>}
      </div>
    </Card>
  );
}

export function RetrievedList({ chunks, compact = false }: { chunks: Retrieved[]; compact?: boolean }) {
  return (
    <div className="space-y-2.5">
      {chunks.map((c) => (
        <div key={c.rank} className={`rounded-lg border bg-white p-3 ${c.used_in_answer ? "border-emerald-300" : "border-slate-200"}`}>
          <div className="flex flex-wrap items-center gap-1.5 text-xs">
            <span className="rounded bg-navy-800 px-1.5 py-0.5 font-semibold text-white">[{c.rank}]</span>
            <FileText className="h-3.5 w-3.5 text-slate-400" />
            <span className="font-medium text-slate-700">{c.filename}</span>
            <span className="ml-auto tabular-nums text-slate-500">relevance {c.score.toFixed(3)}</span>
          </div>
          <div className="mt-1.5 flex flex-wrap gap-1">
            {c.used_in_answer && <Pill tone="emerald">cited in answer</Pill>}
            {c.suspicious && <Pill tone="rose"><AlertTriangle className="h-3 w-3" />possible prompt injection</Pill>}
          </div>
          <p className={`mt-2 whitespace-pre-line text-xs leading-relaxed text-slate-600 ${compact ? "line-clamp-4" : ""}`}>{c.text}</p>
        </div>
      ))}
    </div>
  );
}
