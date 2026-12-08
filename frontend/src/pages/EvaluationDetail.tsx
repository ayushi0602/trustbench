import { ArrowLeft, ClipboardCheck, Trash2 } from "lucide-react";
import { useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { AttributionCard, ClaimsTable, HallucinationCard, ReliabilitySummary, RetrievedList } from "../components/EvaluationView";
import { Button, Card, ErrorBox, Notice, PageHeader, Pill, Spinner } from "../components/ui";
import { api } from "../lib/api";
import { fmtDate } from "../lib/format";
import { useAsync } from "../lib/useAsync";

export default function EvaluationDetailPage() {
  const id = Number(useParams().id);
  const nav = useNavigate();
  const { data, error, loading } = useAsync(() => api.evaluation(id), [id]);
  const [opError, setOpError] = useState<unknown>(null);
  const [saved, setSaved] = useState(false);

  if (loading && !data) return <Spinner />;
  if (!data) return <><ErrorBox error={error} /><Link to="/evaluations" className="text-sm text-navy-600">Back to evaluations</Link></>;
  const ev = { ...data.evaluation, attribution: data.attribution, classification: { label: data.label, source: data.label_source, probabilities: data.label_probabilities } } as typeof data.evaluation;

  return (
    <>
      <Link to="/evaluations" className="mb-3 inline-flex items-center gap-1 text-xs text-slate-500 hover:text-navy-700"><ArrowLeft className="h-3 w-3" />All evaluations</Link>
      <PageHeader title={`Evaluation #${data.id}`} subtitle={`${fmtDate(data.created_at)} · source: ${data.source}`}
        actions={<>
          <Button variant="secondary" icon={<ClipboardCheck className="h-4 w-4" />} disabled={saved}
            onClick={async () => { try { await api.caseFromEvaluation(id); setSaved(true); } catch (e) { setOpError(e); } }}>{saved ? "Saved as regression test" : "Save as regression test"}</Button>
          <Button variant="danger" icon={<Trash2 className="h-4 w-4" />}
            onClick={async () => { if (confirm("Delete this evaluation?")) { await api.deleteEvaluation(id); nav("/evaluations"); } }}>Delete</Button>
        </>} />
      <ErrorBox error={opError} />
      <div className="space-y-6">
        <Card>
          <p className="text-xs font-medium uppercase tracking-wide text-slate-500">Question</p>
          <p className="mt-1 text-sm font-medium text-navy-900">{data.question}</p>
          <div className="mt-4 flex items-center gap-2"><p className="text-xs font-medium uppercase tracking-wide text-slate-500">Answer</p>
            <Pill tone="navy">{data.answer_mode === "extractive" ? "Extractive · no LLM" : data.answer_mode}</Pill></div>
          <p className="mt-1 whitespace-pre-line text-sm leading-relaxed text-slate-700">{data.answer}</p>
        </Card>
        {data.answer_mode === "extractive" && <Notice>This answer was produced in extractive mode: sentences were copied from retrieved chunks. No language model generated it.</Notice>}
        <div className="grid gap-6 lg:grid-cols-2">
          <ReliabilitySummary ev={ev} />
          <AttributionCard ev={ev} />
        </div>
        <ClaimsTable ev={ev} />
        <div className="grid gap-6 lg:grid-cols-2">
          <Card title="Retrieved evidence"><RetrievedList chunks={data.retrieved} /></Card>
          <div className="space-y-6">
            <HallucinationCard ev={ev} />
            <Card title="Classifier features" subtitle="Inputs to the reliability classifier">
              <dl className="grid grid-cols-2 gap-x-4 gap-y-1.5 text-xs">
                {Object.entries(ev.features).map(([k, v]) => (
                  <div key={k} className="flex justify-between border-b border-slate-50 py-1"><dt className="text-slate-500">{k}</dt><dd className="tabular-nums font-medium text-slate-700">{Number.isInteger(v) ? v : v.toFixed(3)}</dd></div>
                ))}
              </dl>
            </Card>
          </div>
        </div>
      </div>
    </>
  );
}
