import { CheckCircle2, ChevronDown, ChevronRight, Zap } from "lucide-react";
import { useState } from "react";
import { Link } from "react-router-dom";
import { AttributionCard } from "../components/EvaluationView";
import { Card, Empty, ErrorBox, FailurePill, LabelBadge, PageHeader, Spinner } from "../components/ui";
import { api } from "../lib/api";
import { FAILURE_COLORS, fmtDate, pct, scoreText } from "../lib/format";
import { useAsync } from "../lib/useAsync";

const CATEGORIES = [
  { key: "Retrieval Failure", desc: "Relevant information was not retrieved (low context sufficiency, or the KB probe found supporting chunks that were missed)." },
  { key: "Evidence Failure", desc: "Retrieved chunks were only partially relevant and did not adequately support the answer." },
  { key: "Generation Failure", desc: "The answer contradicted the evidence or introduced unsupported information despite sufficient context." },
  { key: "Citation Failure", desc: "Claims were supported, but citations were missing, invalid or pointed to the wrong source." },
];

export default function FailuresPage() {
  const [cat, setCat] = useState<string>("");
  const { data, error, loading } = useAsync(() => api.failures({ failure: cat || undefined }), [cat]);
  const all = useAsync(() => api.failures({}), []);
  const [open, setOpen] = useState<number | null>(null);
  const counts = all.data?.category_counts ?? {};

  return (
    <>
      <PageHeader title="Failure Analysis" subtitle="TrustBench attributes each problematic response to the pipeline stage most likely responsible, with the evidence behind that decision." />
      <ErrorBox error={error || all.error} />
      <div className="mb-6 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        {CATEGORIES.map((c) => (
          <button key={c.key} onClick={() => setCat(cat === c.key ? "" : c.key)}
            className={`rounded-xl border bg-white p-4 text-left shadow-card transition ${cat === c.key ? "border-navy-500 ring-2 ring-navy-100" : "border-slate-200 hover:border-slate-300"}`}>
            <div className="flex items-center justify-between">
              <span className="h-2.5 w-2.5 rounded-full" style={{ background: FAILURE_COLORS[c.key] }} />
              <span className="text-2xl font-semibold tabular-nums text-navy-900">{counts[c.key] ?? 0}</span>
            </div>
            <p className="mt-2 text-sm font-semibold text-navy-900">{c.key}</p>
            <p className="mt-1 text-xs leading-relaxed text-slate-500">{c.desc}</p>
          </button>
        ))}
      </div>
      <Card title={cat ? `${cat} cases` : "All failed responses"} subtitle="Counts above include every detected category; the list is filtered by primary category" bodyClass="p-0">
        {loading && !data ? <Spinner /> : !data?.items.length ? (
          <Empty title={cat ? `No ${cat.toLowerCase()} cases` : "No failures detected yet"} icon={cat ? <Zap className="h-5 w-5" /> : <CheckCircle2 className="h-5 w-5" />}>
            Evaluate answers in the <Link to="/playground" className="text-navy-600 underline">Playground</Link> (try “Evaluate external answer” with a hallucinated answer) to see attribution here.
          </Empty>
        ) : (
          <ul className="divide-y divide-slate-100">
            {data.items.map((e) => (
              <li key={e.id}>
                <button className="flex w-full items-start gap-3 px-5 py-3.5 text-left hover:bg-slate-50" onClick={() => setOpen(open === e.id ? null : e.id)}>
                  {open === e.id ? <ChevronDown className="mt-0.5 h-4 w-4 text-slate-400" /> : <ChevronRight className="mt-0.5 h-4 w-4 text-slate-400" />}
                  <div className="min-w-0 flex-1">
                    <div className="flex flex-wrap items-center gap-2"><FailurePill category={e.primary_failure} /><LabelBadge label={e.label} />
                      <span className={`text-xs tabular-nums ${scoreText(e.overall_score)}`}>score {pct(e.overall_score)}</span>
                      <span className="text-xs text-slate-400">#{e.id} · {fmtDate(e.created_at)}</span></div>
                    <p className="mt-1.5 truncate text-sm font-medium text-slate-800">{e.question}</p>
                    <p className="mt-0.5 text-xs text-slate-500">{e.attribution.summary}</p>
                  </div>
                </button>
                {open === e.id && (
                  <div className="space-y-3 bg-slate-50/60 px-5 pb-5 pt-1">
                    <div className="rounded-lg border border-slate-200 bg-white p-3 text-sm"><span className="text-xs font-medium uppercase text-slate-400">Answer</span><p className="mt-1 text-slate-700">{e.answer}</p></div>
                    <AttributionCard ev={{ ...e.evaluation, attribution: e.attribution }} />
                    <Link to={`/evaluations/${e.id}`} className="text-xs font-medium text-navy-600 hover:underline">Open full evaluation →</Link>
                  </div>
                )}
              </li>
            ))}
          </ul>
        )}
      </Card>
    </>
  );
}
