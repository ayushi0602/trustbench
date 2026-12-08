import { Activity, BookOpen, Gauge, RotateCcw, ShieldCheck } from "lucide-react";
import { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import {
  Bar, BarChart, CartesianGrid, Cell, Legend, Line, LineChart, Pie, PieChart, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import { Button, Card, Empty, ErrorBox, FailurePill, LabelBadge, PageHeader, Select, Spinner, Stat, inputCls } from "../components/ui";
import { api, type Filters } from "../lib/api";
import { FAILURE_COLORS, LABEL_COLORS, fmtDate, pct, scoreText } from "../lib/format";
import { useAsync } from "../lib/useAsync";

const axis = { fontSize: 11, fill: "#64748b" };

export default function DashboardPage() {
  const [filters, setFilters] = useState<Filters>({});
  const { data, error, loading } = useAsync(() => api.dashboard(filters), [JSON.stringify(filters)]);
  const nav = useNavigate();
  const set = (k: keyof Filters) => (v: string) => setFilters((f) => ({ ...f, [k]: v || undefined }));

  const labelData = data ? Object.entries(data.label_distribution).map(([name, value]) => ({ name, value })) : [];
  const hasData = !!data && data.total_evaluations > 0;

  return (
    <>
      <PageHeader title="Dashboard" subtitle="Reliability overview of your RAG pipeline. All scores are heuristic indicators computed by TrustBench, not ground-truth accuracy."
        actions={
          <div className="flex flex-wrap items-center gap-2">
            <input type="date" className={`${inputCls} !w-auto !py-1.5`} value={filters.date_from ?? ""} onChange={(e) => set("date_from")(e.target.value)} aria-label="From date" />
            <span className="text-xs text-slate-400">to</span>
            <input type="date" className={`${inputCls} !w-auto !py-1.5`} value={filters.date_to ?? ""} onChange={(e) => set("date_to")(e.target.value)} aria-label="To date" />
            <Select value={filters.document_id ?? ""} onChange={set("document_id")}
              options={[{ value: "", label: "All documents" }, ...(data?.documents ?? []).map((d) => ({ value: String(d.id), label: d.filename }))]} className="max-w-[200px]" />
            <Select value={filters.label ?? ""} onChange={set("label")}
              options={[{ value: "", label: "All labels" }, ...["Reliable", "Needs Review", "Unreliable"].map((l) => ({ value: l, label: l }))]} />
            {Object.values(filters).some(Boolean) && <Button variant="ghost" icon={<RotateCcw className="h-3.5 w-3.5" />} onClick={() => setFilters({})}>Reset</Button>}
          </div>
        } />
      <ErrorBox error={error} />
      {loading && !data && <Spinner />}
      {data && (
        <div className="space-y-6">
          <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
            <Stat label="Documents indexed" value={data.total_documents} hint={`${data.total_chunks} chunks in FAISS`} icon={<BookOpen className="h-4 w-4" />} />
            <Stat label="Questions evaluated" value={data.total_evaluations} hint="Playground + regression runs" icon={<Activity className="h-4 w-4" />} />
            <Stat label="Avg reliability" value={<span className={data.average_reliability !== null ? scoreText(data.average_reliability) : ""}>{pct(data.average_reliability)}</span>} hint="Mean heuristic overall score" icon={<Gauge className="h-4 w-4" />} />
            <Stat label="Security suite" value={data.security ? `${data.security.passed}/${data.security.total}` : "—"} hint={data.security ? `Last run ${fmtDate(data.security.created_at)}` : <Link to="/security" className="text-navy-600 hover:underline">Run the suite</Link>} icon={<ShieldCheck className="h-4 w-4" />} />
          </div>

          {!hasData ? (
            <Card><Empty title="No evaluations match" icon={<Activity className="h-5 w-5" />}>
              {data.total_documents === 0 ? <>Start by loading documents in the <Link className="text-navy-600 underline" to="/knowledge-base">Knowledge Base</Link>, then ask questions in the <Link className="text-navy-600 underline" to="/playground">Playground</Link>.</>
                : <>Ask questions in the <Link className="text-navy-600 underline" to="/playground">RAG Playground</Link> or run <Link className="text-navy-600 underline" to="/regression">regression tests</Link> to populate the dashboard.</>}
            </Empty></Card>
          ) : (
            <>
              <div className="grid gap-6 lg:grid-cols-3">
                <Card title="Reliability distribution" subtitle="Classifier labels">
                  <ResponsiveContainer width="100%" height={220}>
                    <PieChart>
                      <Pie data={labelData} dataKey="value" nameKey="name" innerRadius={55} outerRadius={85} paddingAngle={2} stroke="none">
                        {labelData.map((d) => <Cell key={d.name} fill={LABEL_COLORS[d.name]} />)}
                      </Pie>
                      <Tooltip />
                      <Legend iconType="circle" wrapperStyle={{ fontSize: 12 }} />
                    </PieChart>
                  </ResponsiveContainer>
                </Card>
                <Card title="Retrieval & evidence coverage trend" subtitle="Last 50 evaluations, in order" className="lg:col-span-2">
                  <ResponsiveContainer width="100%" height={220}>
                    <LineChart data={data.series} margin={{ left: -20, right: 8, top: 8 }}>
                      <CartesianGrid stroke="#f1f5f9" />
                      <XAxis dataKey="id" tick={axis} tickFormatter={(v) => `#${v}`} />
                      <YAxis domain={[0, 1]} tick={axis} tickFormatter={(v) => `${v * 100}%`} />
                      <Tooltip formatter={(v: number) => pct(v)} labelFormatter={(v) => `Evaluation #${v}`} />
                      <Legend wrapperStyle={{ fontSize: 12 }} />
                      <Line type="monotone" dataKey="retrieval_relevance" name="Retrieval relevance" stroke="#1b2b55" strokeWidth={2} dot={false} />
                      <Line type="monotone" dataKey="evidence_coverage" name="Evidence coverage" stroke="#10b981" strokeWidth={2} dot={false} />
                      <Line type="monotone" dataKey="overall" name="Overall" stroke="#94a3b8" strokeDasharray="4 3" dot={false} />
                    </LineChart>
                  </ResponsiveContainer>
                </Card>
              </div>
              <div className="grid gap-6 lg:grid-cols-3">
                <Card title="Most common failure categories" subtitle="Primary attributed failure">
                  {data.failure_categories.length === 0 ? <Empty title="No failures detected" /> : (
                    <ResponsiveContainer width="100%" height={220}>
                      <BarChart data={data.failure_categories} layout="vertical" margin={{ left: 0, right: 12 }} maxBarSize={36}>
                        <CartesianGrid stroke="#f1f5f9" horizontal={false} />
                        <XAxis type="number" tick={axis} allowDecimals={false} />
                        <YAxis type="category" dataKey="category" tick={axis} width={84} tickFormatter={(v: string) => v.replace(" Failure", "")} />
                        <Tooltip />
                        <Bar dataKey="n" name="Count" radius={[0, 4, 4, 0]}>
                          {data.failure_categories.map((d) => <Cell key={d.category} fill={FAILURE_COLORS[d.category]} />)}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  )}
                </Card>
                <Card title="Regression test results" subtitle="Recent runs" className="lg:col-span-2"
                  actions={<Link to="/regression" className="text-xs font-medium text-navy-600 hover:underline">Open</Link>}>
                  {data.regression.history.length === 0 ? <Empty title="No regression runs yet" /> : (
                    <ResponsiveContainer width="100%" height={220}>
                      <BarChart data={data.regression.history.map((r) => ({ ...r, run: `#${r.id}` }))} margin={{ left: -20, right: 8 }} maxBarSize={48}>
                        <CartesianGrid stroke="#f1f5f9" vertical={false} />
                        <XAxis dataKey="run" tick={axis} />
                        <YAxis tick={axis} allowDecimals={false} />
                        <Tooltip />
                        <Legend wrapperStyle={{ fontSize: 12 }} />
                        <Bar dataKey="passed" stackId="a" name="Passed" fill="#10b981" />
                        <Bar dataKey="needs_review" stackId="a" name="Needs review" fill="#f59e0b" />
                        <Bar dataKey="failed" stackId="a" name="Failed" fill="#e11d48" radius={[4, 4, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  )}
                </Card>
              </div>
              <Card title="Recent evaluation history" bodyClass="overflow-x-auto"
                actions={<Link to="/evaluations" className="text-xs font-medium text-navy-600 hover:underline">View all</Link>}>
                <table className="data">
                  <thead><tr><th>#</th><th>Question</th><th>Mode</th><th>Score</th><th>Label</th><th>Failure</th><th>When</th></tr></thead>
                  <tbody>
                    {data.recent_evaluations.map((e) => (
                      <tr key={e.id} className="clickable" onClick={() => nav(`/evaluations/${e.id}`)}>
                        <td className="text-slate-400">{e.id}</td>
                        <td className="max-w-md truncate text-slate-800">{e.question}</td>
                        <td className="text-xs text-slate-500">{e.answer_mode}</td>
                        <td className={`tabular-nums font-medium ${scoreText(e.overall_score)}`}>{pct(e.overall_score)}</td>
                        <td><LabelBadge label={e.label} /></td>
                        <td><FailurePill category={e.primary_failure} /></td>
                        <td className="whitespace-nowrap text-xs text-slate-500">{fmtDate(e.created_at)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </Card>
            </>
          )}
        </div>
      )}
    </>
  );
}
