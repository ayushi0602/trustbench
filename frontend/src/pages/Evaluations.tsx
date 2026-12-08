import { Activity, Brain, ChevronLeft, ChevronRight } from "lucide-react";
import { Fragment, useState } from "react";
import { useNavigate } from "react-router-dom";
import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Button, Card, Empty, ErrorBox, FailurePill, LabelBadge, Notice, PageHeader, Select, Spinner, Stat, inputCls } from "../components/ui";
import { api, type Filters } from "../lib/api";
import { SCORE_KEYS, SCORE_LABELS, fmtDate, pct, scoreText } from "../lib/format";
import { useAsync } from "../lib/useAsync";

const PAGE = 25;

export default function EvaluationsPage() {
  const [tab, setTab] = useState<"results" | "model">("results");
  return (
    <>
      <PageHeader title="Evaluation Results" subtitle="Every evaluated response with its metric breakdown, plus the reliability classifier's model card."
        actions={
          <div className="flex rounded-lg border border-slate-200 bg-white p-1">
            {([["results", "Results", Activity], ["model", "Classifier model card", Brain]] as const).map(([k, l, Icon]) => (
              <button key={k} onClick={() => setTab(k)} className={`flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium ${tab === k ? "bg-navy-800 text-white" : "text-slate-600 hover:bg-slate-100"}`}><Icon className="h-3.5 w-3.5" />{l}</button>
            ))}
          </div>
        } />
      {tab === "results" ? <Results /> : <ModelCard />}
    </>
  );
}

function Results() {
  const [f, setF] = useState<Filters>({});
  const [offset, setOffset] = useState(0);
  const { data, error, loading } = useAsync(() => api.evaluations({ ...f, limit: PAGE, offset }), [JSON.stringify(f), offset]);
  const nav = useNavigate();
  const set = (k: keyof Filters) => (v: string) => { setOffset(0); setF((x) => ({ ...x, [k]: v || undefined })); };

  return (
    <Card bodyClass="overflow-x-auto" title={`${data?.total ?? 0} evaluations`}
      actions={
        <div className="flex flex-wrap gap-2">
          <input type="date" className={`${inputCls} !w-auto !py-1`} value={f.date_from ?? ""} onChange={(e) => set("date_from")(e.target.value)} aria-label="From" />
          <Select value={f.label ?? ""} onChange={set("label")} options={[{ value: "", label: "All labels" }, ...["Reliable", "Needs Review", "Unreliable"].map((l) => ({ value: l, label: l }))]} />
          <Select value={f.source ?? ""} onChange={set("source")} options={[{ value: "", label: "All sources" }, { value: "playground", label: "Playground" }, { value: "regression", label: "Regression" }]} />
          <Select value={f.failure ?? ""} onChange={set("failure")} options={[{ value: "", label: "Any failure" }, ...["Retrieval Failure", "Evidence Failure", "Generation Failure", "Citation Failure"].map((l) => ({ value: l, label: l }))]} />
        </div>
      }>
      <ErrorBox error={error} />
      {loading && !data ? <Spinner /> : !data?.items.length ? <Empty title="No evaluations found" icon={<Activity className="h-5 w-5" />}>Ask questions in the RAG Playground to create evaluations.</Empty> : (
        <>
          <table className="data">
            <thead><tr><th>#</th><th>Question</th><th>Overall</th>{SCORE_KEYS.map((k) => <th key={k} className="whitespace-nowrap">{SCORE_LABELS[k].split(" ")[0]}</th>)}<th>Label</th><th>Failure</th><th>When</th></tr></thead>
            <tbody>
              {data.items.map((e) => (
                <tr key={e.id} className="clickable" onClick={() => nav(`/evaluations/${e.id}`)}>
                  <td className="text-slate-400">{e.id}</td>
                  <td className="max-w-xs"><p className="truncate text-slate-800">{e.question}</p><p className="truncate text-xs text-slate-400">{e.answer_mode} · {e.source}</p></td>
                  <td className={`font-semibold tabular-nums ${scoreText(e.overall_score)}`}>{pct(e.overall_score)}</td>
                  {SCORE_KEYS.map((k) => <td key={k} className={`tabular-nums ${e.scores[k] === undefined ? "text-slate-400" : scoreText(e.scores[k])}`}>{pct(e.scores[k])}</td>)}
                  <td><LabelBadge label={e.label} /></td>
                  <td><FailurePill category={e.primary_failure} /></td>
                  <td className="whitespace-nowrap text-xs text-slate-500">{fmtDate(e.created_at)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <div className="flex items-center justify-between border-t border-slate-100 px-4 py-3 text-xs text-slate-500">
            <span>{offset + 1}–{Math.min(offset + PAGE, data.total)} of {data.total}</span>
            <div className="flex gap-2">
              <Button variant="secondary" className="!px-2 !py-1" disabled={offset === 0} onClick={() => setOffset(offset - PAGE)} icon={<ChevronLeft className="h-3.5 w-3.5" />}>Prev</Button>
              <Button variant="secondary" className="!px-2 !py-1" disabled={offset + PAGE >= data.total} onClick={() => setOffset(offset + PAGE)}>Next<ChevronRight className="h-3.5 w-3.5" /></Button>
            </div>
          </div>
        </>
      )}
    </Card>
  );
}

function ModelCard() {
  const { data, error, loading } = useAsync(api.classifier, []);
  if (loading && !data) return <Spinner />;
  if (!data) return <ErrorBox error={error} />;
  const { info, report, attribution_report: ar } = data;
  if (!info.available || !report) {
    return <Card><Empty title="No trained classifier" icon={<Brain className="h-5 w-5" />}>{info.message} Train it with <code>python scripts/build_training_data.py && python scripts/train_classifier.py</code>.</Empty></Card>;
  }
  const labels = report.test_confusion_matrix.labels;
  const cls = report.test_classification_report as Record<string, { precision: number; recall: number; "f1-score": number; support: number }>;
  const exp = report.explanation;
  const importance = exp.type.startsWith("impurity")
    ? Object.entries(exp.values as Record<string, number>).map(([k, v]) => ({ feature: k, value: v }))
    : Object.keys((exp.values as Record<string, Record<string, number>>)["Unreliable"]).map((k) => ({
        feature: k, value: (exp.values as Record<string, Record<string, number>>)["Unreliable"][k],
      }));
  importance.sort((a, b) => Math.abs(b.value) - Math.abs(a.value));
  const max = Math.max(...report.test_confusion_matrix.matrix.flat());

  return (
    <div className="space-y-6">
      <Notice tone="warn"><b>Dataset disclosure:</b> {info.dataset?.disclosure}</Notice>
      <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        <Stat label="Model" value={<span className="text-lg">{info.model_type?.replace("_", " ")}</span>} hint={`Trained ${fmtDate(info.trained_at)}`} />
        <Stat label="Test macro-F1" value={info.test_macro_f1?.toFixed(3)} hint={`${info.split?.test_rows} held-out rows, ${info.split?.test_groups} unseen questions`} />
        <Stat label="CV macro-F1" value={info.cv_macro_f1_mean?.toFixed(3)} hint={`± ${info.cv_macro_f1_std?.toFixed(3)} (5-fold GroupKFold)`} />
        <Stat label="Rule baseline F1" value={info.rule_fallback_test_macro_f1?.toFixed(3)} hint="Transparent rules on the same test set" />
      </div>
      <div className="grid gap-6 lg:grid-cols-2">
        <Card title="Per-class metrics (held-out test set)" bodyClass="overflow-x-auto">
          <table className="data">
            <thead><tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1</th><th>Support</th></tr></thead>
            <tbody>{labels.map((l) => (
              <tr key={l}><td><LabelBadge label={l} /></td><td className="tabular-nums">{cls[l].precision.toFixed(3)}</td><td className="tabular-nums">{cls[l].recall.toFixed(3)}</td>
                <td className="tabular-nums font-medium">{cls[l]["f1-score"].toFixed(3)}</td><td className="tabular-nums text-slate-500">{cls[l].support}</td></tr>
            ))}</tbody>
          </table>
        </Card>
        <Card title="Confusion matrix" subtitle="Rows = true label, columns = predicted">
          <div className="grid grid-cols-4 gap-1 text-center text-xs">
            <div />
            {labels.map((l) => <div key={l} className="py-1 font-medium text-slate-500">{l}</div>)}
            {report.test_confusion_matrix.matrix.map((row, i) => (
              <Fragment key={i}>
                <div className="flex items-center justify-end pr-2 font-medium text-slate-500">{labels[i]}</div>
                {row.map((v, j) => (
                  <div key={`${i}${j}`} className="rounded-md py-4 text-sm font-semibold tabular-nums"
                    style={{ background: i === j ? `rgba(16,185,129,${0.12 + 0.6 * v / max})` : v ? `rgba(225,29,72,${0.1 + 0.5 * v / max})` : "#f8fafc", color: v / max > 0.5 ? "#fff" : "#334155" }}>{v}</div>
                ))}
              </Fragment>
            ))}
          </div>
        </Card>
      </div>
      <div className="grid gap-6 lg:grid-cols-2">
        <Card title={exp.type.startsWith("impurity") ? "Feature importance" : "Coefficients for “Unreliable”"} subtitle={exp.type}>
          <ResponsiveContainer width="100%" height={260}>
            <BarChart data={importance} layout="vertical" margin={{ left: 70, right: 12 }}>
              <CartesianGrid stroke="#f1f5f9" horizontal={false} />
              <XAxis type="number" tick={{ fontSize: 11, fill: "#64748b" }} />
              <YAxis type="category" dataKey="feature" tick={{ fontSize: 11, fill: "#64748b" }} width={150} />
              <Tooltip formatter={(v: number) => v.toFixed(4)} />
              <Bar dataKey="value" radius={[0, 4, 4, 0]}>{importance.map((d) => <Cell key={d.feature} fill={d.value >= 0 ? "#1b2b55" : "#94a3b8"} />)}</Bar>
            </BarChart>
          </ResponsiveContainer>
        </Card>
        <Card title="Training setup">
          <dl className="space-y-2 text-sm">
            {[["Split method", String(info.split?.method)], ["Train / val / test rows", `${info.split?.train_rows} / ${info.split?.validation_rows} / ${info.split?.test_rows}`],
              ["Validation macro-F1", Object.entries(info.validation_macro_f1 ?? {}).map(([k, v]) => `${k.replace("_", " ")} ${v}`).join(" · ")],
              ["Label counts", Object.entries(info.dataset?.label_counts ?? {}).map(([k, v]) => `${k}: ${v}`).join(" · ")],
              ["Features", (info.features ?? []).join(", ")]].map(([k, v]) => (
              <div key={k} className="grid grid-cols-3 gap-2 border-b border-slate-50 pb-2"><dt className="text-slate-500">{k}</dt><dd className="col-span-2 text-slate-700">{v}</dd></div>
            ))}
          </dl>
          {ar && (
            <div className="mt-4 rounded-lg bg-slate-50 p-3 text-xs text-slate-600">
              <p className="font-semibold text-slate-700">Failure attribution (measured)</p>
              <p className="mt-1">Accuracy {pct(ar.attribution_accuracy, 1)} on {ar.attribution_cases} constructed failure cases; {pct(ar.clean_false_positive_rate, 1)} of {ar.clean_cases} clean answers wrongly flagged.</p>
              <p className="mt-1">{Object.entries(ar.per_category_accuracy).map(([k, v]) => `${k.replace(" Failure", "")}: ${pct(v)}`).join(" · ")}</p>
              <p className="mt-1 italic">{ar.note} Attribution thresholds were tuned on this same data, so these figures are in-sample.</p>
            </div>
          )}
        </Card>
      </div>
    </div>
  );
}
