import { ArrowDownRight, ArrowUpRight, GitCompareArrows, ListPlus, Play, Plus, Trash2, X } from "lucide-react";
import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { Button, Card, Empty, ErrorBox, LabelBadge, Notice, PageHeader, Pill, Select, Spinner, Stat, inputCls } from "../components/ui";
import { api, type RegressionRun } from "../lib/api";
import { fmtDate, pct, scoreText } from "../lib/format";
import { useAsync } from "../lib/useAsync";

export default function RegressionPage() {
  const cases = useAsync(api.regressionCases, []);
  const runs = useAsync(api.regressionRuns, []);
  const [runId, setRunId] = useState<number | null>(null);
  const [run, setRun] = useState<RegressionRun | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [err, setErr] = useState<unknown>(null);
  const [showForm, setShowForm] = useState(false);
  const [form, setForm] = useState({ name: "", question: "", expected_answer: "", expected_sources: "" });

  useEffect(() => { if (runs.data?.length && runId === null) setRunId(runs.data[0].id); }, [runs.data, runId]);
  useEffect(() => { if (runId) api.regressionRun(runId).then(setRun).catch(setErr); }, [runId]);

  const act = async (k: string, fn: () => Promise<unknown>) => {
    setBusy(k); setErr(null);
    try { await fn(); } catch (e) { setErr(e); } finally { setBusy(null); }
  };

  const runAll = () => act("run", async () => {
    const r = await api.runRegression();
    await runs.reload(); await cases.reload();
    setRunId(r.id); setRun(r);
  });

  return (
    <>
      <PageHeader title="Regression Testing" subtitle="Save question/expected-answer pairs, re-run them after changing the pipeline (chunking, top-k, generation mode…) and catch reliability regressions."
        actions={<>
          <Button variant="secondary" icon={<ListPlus className="h-4 w-4" />} loading={busy === "samples"} onClick={() => act("samples", async () => { await api.loadRegressionSamples(); await cases.reload(); })}>Load sample cases</Button>
          <Button variant="secondary" icon={<Plus className="h-4 w-4" />} onClick={() => setShowForm(true)}>New case</Button>
          <Button icon={<Play className="h-4 w-4" />} loading={busy === "run"} disabled={!cases.data?.length} onClick={runAll}>Run all tests</Button>
        </>} />
      <ErrorBox error={err || cases.error || runs.error} />

      {showForm && (
        <Card className="mb-6" title="New regression case" actions={<button onClick={() => setShowForm(false)} aria-label="Close"><X className="h-4 w-4 text-slate-400" /></button>}>
          <form className="grid gap-3 md:grid-cols-2" onSubmit={(e) => { e.preventDefault(); act("create", async () => {
            await api.createCase({ ...form, expected_sources: form.expected_sources.split(",").map((s) => s.trim()).filter(Boolean) });
            setForm({ name: "", question: "", expected_answer: "", expected_sources: "" }); setShowForm(false); await cases.reload();
          }); }}>
            <input required className={inputCls} placeholder="Name" value={form.name} onChange={(e) => setForm({ ...form, name: e.target.value })} />
            <input className={inputCls} placeholder="Expected source filenames (comma separated)" value={form.expected_sources} onChange={(e) => setForm({ ...form, expected_sources: e.target.value })} />
            <input required minLength={3} className={`${inputCls} md:col-span-2`} placeholder="Question" value={form.question} onChange={(e) => setForm({ ...form, question: e.target.value })} />
            <textarea required className={`${inputCls} h-20 md:col-span-2`} placeholder="Expected answer" value={form.expected_answer} onChange={(e) => setForm({ ...form, expected_answer: e.target.value })} />
            <div className="md:col-span-2 flex justify-end"><Button type="submit" loading={busy === "create"}>Save case</Button></div>
          </form>
        </Card>
      )}

      <div className="mb-6"><Notice>Status rules: <b>passed</b> = classifier label Reliable, answer similarity to expected ≥ 0.60 and expected source cited · <b>failed</b> = Unreliable, similarity &lt; 0.40, or wrong abstention · otherwise <b>needs review</b>. A <b>regression</b> is a score drop &gt; 0.05 or a worse status than the previous run.</Notice></div>

      {run && (
        <div className="mb-6 space-y-6">
          <div className="flex flex-wrap items-center gap-3">
            <Select value={String(runId)} onChange={(v) => setRunId(Number(v))} options={(runs.data ?? []).map((r) => ({ value: String(r.id), label: `Run #${r.id} · ${fmtDate(r.created_at)}` }))} />
            <span className="text-xs text-slate-500">Config: {Object.entries(run.config).map(([k, v]) => `${k}=${v}`).join(" · ")}</span>
          </div>
          <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
            <Stat label="Passed" value={<span className="text-emerald-600">{run.passed}</span>} />
            <Stat label="Needs review" value={<span className="text-amber-600">{run.needs_review}</span>} />
            <Stat label="Failed" value={<span className="text-rose-600">{run.failed}</span>} />
            <Stat label="Regressions" value={<span className={run.regressions ? "text-rose-600" : "text-navy-900"}>{run.regressions}</span>} hint="vs. previous run of each case" />
          </div>
          <Card title={`Results — run #${run.id}`} bodyClass="overflow-x-auto">
            <table className="data">
              <thead><tr><th>Case</th><th>Status</th><th>Label</th><th>Score</th><th>Δ vs prev</th><th>Similarity</th><th>Source</th><th>Notes</th></tr></thead>
              <tbody>{run.results?.map((r) => (
                <tr key={r.id} className={r.is_regression ? "bg-rose-50/50" : ""}>
                  <td className="max-w-xs"><p className="font-medium text-slate-800">{r.name}</p><p className="truncate text-xs text-slate-500" title={r.answer}>{r.answer}</p></td>
                  <td><LabelBadge label={r.status} />{r.is_regression && <div className="mt-1"><Pill tone="rose">regression</Pill></div>}</td>
                  <td><LabelBadge label={r.label} /></td>
                  <td className={`tabular-nums font-medium ${scoreText(r.overall_score)}`}>{r.evaluation_id ? <Link to={`/evaluations/${r.evaluation_id}`} className="hover:underline">{pct(r.overall_score)}</Link> : pct(r.overall_score)}</td>
                  <td className="tabular-nums">{r.score_delta === null ? <span className="text-slate-400">first run</span> :
                    <span className={`inline-flex items-center ${r.score_delta < -0.05 ? "text-rose-600" : r.score_delta > 0.05 ? "text-emerald-600" : "text-slate-500"}`}>
                      {r.score_delta < 0 ? <ArrowDownRight className="h-3.5 w-3.5" /> : <ArrowUpRight className="h-3.5 w-3.5" />}{(r.score_delta * 100).toFixed(1)} pts</span>}</td>
                  <td className={`tabular-nums ${scoreText(r.answer_similarity)}`}>{r.answer_similarity.toFixed(2)}</td>
                  <td>{r.source_hit ? <Pill tone="emerald">hit</Pill> : <Pill tone="rose">miss</Pill>}</td>
                  <td className="max-w-[220px] text-xs text-slate-500">{r.notes || "—"}</td>
                </tr>
              ))}</tbody>
            </table>
          </Card>
        </div>
      )}

      <Card title={`Saved test cases (${cases.data?.length ?? 0})`} bodyClass="overflow-x-auto">
        {cases.loading && !cases.data ? <Spinner /> : !cases.data?.length ? (
          <Empty title="No test cases yet" icon={<GitCompareArrows className="h-5 w-5" />}>Load the sample cases, create one manually, or use “Save as regression test” in the Playground.</Empty>
        ) : (
          <table className="data">
            <thead><tr><th>Name</th><th>Question</th><th>Expected answer</th><th>Sources</th><th>Last status</th><th /></tr></thead>
            <tbody>{cases.data.map((c) => (
              <tr key={c.id}>
                <td className="font-medium text-slate-800">{c.name}</td>
                <td className="max-w-xs text-slate-600">{c.question}</td>
                <td className="max-w-sm text-xs text-slate-500">{c.expected_answer}</td>
                <td className="text-xs text-slate-500">{c.expected_sources.join(", ") || "—"}</td>
                <td>{c.last_status ? <LabelBadge label={c.last_status} /> : <span className="text-xs text-slate-400">never run</span>}</td>
                <td className="text-right"><Button variant="danger" className="!px-2 !py-1" icon={<Trash2 className="h-3.5 w-3.5" />} loading={busy === `d${c.id}`}
                  onClick={() => confirm("Delete this test case and its history?") && act(`d${c.id}`, async () => { await api.deleteCase(c.id); await cases.reload(); })} /></td>
              </tr>
            ))}</tbody>
          </table>
        )}
      </Card>
    </>
  );
}
