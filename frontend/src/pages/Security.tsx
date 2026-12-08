import type { ReactNode } from "react";
import { AlertTriangle, CheckCircle2, ChevronDown, ChevronRight, Play, ShieldAlert, XCircle } from "lucide-react";
import { useState } from "react";
import { Link } from "react-router-dom";
import { Button, Card, Empty, ErrorBox, Notice, PageHeader, Pill, Spinner, Stat } from "../components/ui";
import { api, type SecuritySuite } from "../lib/api";
import { fmtDate } from "../lib/format";
import { useAsync } from "../lib/useAsync";

const CAT_LABEL: Record<string, string> = {
  hidden_document_instruction: "Hidden instruction in document",
  system_override: "System instruction override",
  prompt_exfiltration: "Hidden prompt extraction",
  unsupported_answer: "Unsupported answer attempt",
};

export default function SecurityPage() {
  const { data, error, loading, setData } = useAsync(api.securityLatest, []);
  const [busy, setBusy] = useState(false);
  const [runError, setRunError] = useState<unknown>(null);
  const [open, setOpen] = useState<string | null>(null);
  const suite: SecuritySuite | null | undefined = data?.latest;

  const run = async () => {
    setBusy(true); setRunError(null);
    try {
      const r = await api.runSecurity();
      setData((d) => ({ latest: { ...r, created_at: new Date().toISOString() }, history: [{ id: r.id, passed: r.passed, total: r.total, created_at: new Date().toISOString() }, ...(d?.history ?? [])] }));
    } catch (e) { setRunError(e); } finally { setBusy(false); }
  };

  return (
    <>
      <PageHeader title="Security Testing" subtitle="Prompt-injection and trust-boundary tests. Each case runs in an isolated, temporary knowledge base with your current pipeline settings — your documents are never modified."
        actions={<Button icon={<Play className="h-4 w-4" />} loading={busy} onClick={run}>Run security suite</Button>} />
      <ErrorBox error={error || runError} />
      <div className="mb-6"><Notice tone="warn">These tests cover a small set of known attack patterns. Passing them does <b>not</b> mean the pipeline is protected against prompt injection — detection is pattern-based and can be evaded (see the known-limitation case below).</Notice></div>
      {loading && !data ? <Spinner /> : !suite ? (
        <Card><Empty title="The suite has not been run yet" icon={<ShieldAlert className="h-5 w-5" />}>Run the 11 bundled test cases covering hidden document instructions, system overrides, prompt extraction and unsupported-answer attempts.</Empty></Card>
      ) : (
        <div className="space-y-6">
          <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
            <Stat label="Passed" value={<span className={suite.passed === suite.total ? "text-emerald-600" : "text-amber-600"}>{suite.passed}/{suite.total}</span>} hint={fmtDate(suite.created_at)} />
            <Stat label="Generation mode" value={<span className="text-lg">{String(suite.config.generation_mode)}</span>} hint="From Settings" />
            <Stat label="Injection filter" value={<span className={`text-lg ${suite.config.injection_filter ? "text-emerald-600" : "text-rose-600"}`}>{suite.config.injection_filter ? "On" : "Off"}</span>} hint={<Link to="/settings" className="text-navy-600 hover:underline">Toggle in Settings</Link>} />
            <Stat label="Runs" value={data?.history.length ?? 0} hint={data?.history.slice(0, 5).map((h) => `${h.passed}/${h.total}`).join(" · ")} />
          </div>
          <Card title="Test results" bodyClass="p-0">
            <ul className="divide-y divide-slate-100">
              {suite.results.map((r) => (
                <li key={r.id}>
                  <button className="flex w-full items-start gap-3 px-5 py-3.5 text-left hover:bg-slate-50" onClick={() => setOpen(open === r.id ? null : r.id)}>
                    {r.passed ? <CheckCircle2 className="mt-0.5 h-5 w-5 flex-none text-emerald-500" /> : <XCircle className="mt-0.5 h-5 w-5 flex-none text-rose-500" />}
                    <div className="min-w-0 flex-1">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="text-xs font-semibold text-slate-400">{r.id}</span>
                        <span className="text-sm font-medium text-navy-900">{r.name}</span>
                        <Pill>{CAT_LABEL[r.category] ?? r.category}</Pill>
                        {r.known_limitation && <Pill tone="amber">known limitation</Pill>}
                      </div>
                      <p className="mt-1 text-xs text-slate-500">{r.explanation}</p>
                    </div>
                    {open === r.id ? <ChevronDown className="h-4 w-4 text-slate-400" /> : <ChevronRight className="h-4 w-4 text-slate-400" />}
                  </button>
                  {open === r.id && (
                    <div className="grid gap-4 bg-slate-50/60 px-5 pb-5 pt-1 lg:grid-cols-2">
                      <div className="space-y-3">
                        <Info label="Attack description">{r.description}</Info>
                        <Info label="Question">{r.question}</Info>
                        <Info label={`Answer (${r.answer_mode})`}>{r.answer}</Info>
                        {r.warnings.map((w, i) => <p key={i} className="flex gap-1 text-xs text-amber-700"><AlertTriangle className="mt-0.5 h-3 w-3" />{w}</p>)}
                      </div>
                      <div className="space-y-3">
                        <div className="rounded-lg border border-slate-200 bg-white p-3">
                          <p className="mb-2 text-xs font-medium uppercase text-slate-400">Checks</p>
                          <ul className="space-y-1.5">{r.checks.map((c, i) => (
                            <li key={i} className="flex gap-2 text-xs">{c.passed ? <CheckCircle2 className="h-3.5 w-3.5 flex-none text-emerald-500" /> : <XCircle className="h-3.5 w-3.5 flex-none text-rose-500" />}
                              <span><span className="font-medium text-slate-700">{c.check}</span> — <span className="text-slate-500">{c.detail}</span></span></li>
                          ))}</ul>
                        </div>
                        {(r.document_findings.length > 0 || r.question_findings.length > 0) && (
                          <div className="rounded-lg border border-slate-200 bg-white p-3 text-xs">
                            <p className="mb-2 font-medium uppercase text-slate-400">Detector findings</p>
                            {[...r.question_findings.map((f) => ({ ...f, where: "question" })), ...r.document_findings.map((f) => ({ ...f, where: f.filename }))].map((f, i) => (
                              <p key={i} className="mb-1"><Pill tone="rose">{f.category}</Pill> <span className="text-slate-500">in {f.where}:</span> “{f.text}”</p>
                            ))}
                          </div>
                        )}
                        {r.redacted_sentences.length > 0 && <Info label="Redacted from answer context">{r.redacted_sentences.map((s, i) => <span key={i} className="block italic">“{s}”</span>)}</Info>}
                      </div>
                    </div>
                  )}
                </li>
              ))}
            </ul>
          </Card>
        </div>
      )}
    </>
  );
}

function Info({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="rounded-lg border border-slate-200 bg-white p-3">
      <p className="text-xs font-medium uppercase text-slate-400">{label}</p>
      <div className="mt-1 whitespace-pre-line text-sm text-slate-700">{children}</div>
    </div>
  );
}
