import { AlertTriangle, Bot, ClipboardCheck, ExternalLink, FileSearch, Send, ShieldAlert, Sparkles, User } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { AttributionCard, ClaimsTable, HallucinationCard, ReliabilitySummary, RetrievedList } from "../components/EvaluationView";
import { Button, Card, Empty, ErrorBox, LabelBadge, Notice, PageHeader, Pill, inputCls } from "../components/ui";
import { api, type AskResponse } from "../lib/api";
import { pct } from "../lib/format";

const EXAMPLES = [
  "How long is the Aurora X1 warranty?",
  "How quickly must the on-call engineer acknowledge a SEV1 page?",
  "What are Lumora's supplier invoice payment terms?",
  "How many days of paid annual leave do full-time employees get?",
  "What is the retail price of the Aurora X1?",
];
const EXTERNAL_EXAMPLE = {
  q: "How long is thermostat telemetry data retained?",
  a: "Thermostat telemetry data is retained for 36 months [1]. It is also sold to energy utilities to improve grid planning [1].",
};

type Mode = "ask" | "external";

const MODE_TONE: Record<string, "navy" | "emerald" | "amber" | "rose" | "slate"> = {
  extractive: "navy", ollama: "emerald", fallback: "amber", refusal: "rose", external: "slate",
};

export default function PlaygroundPage() {
  const [mode, setMode] = useState<Mode>("ask");
  const [question, setQuestion] = useState("");
  const [answer, setAnswer] = useState("");
  const [turns, setTurns] = useState<AskResponse[]>([]);
  const [selected, setSelected] = useState<number>(-1);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [saved, setSaved] = useState<Record<number, boolean>>({});
  const endRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }, [turns.length]);

  const submit = async (q = question) => {
    if (q.trim().length < 3 || (mode === "external" && !answer.trim())) return;
    setBusy(true); setError(null);
    try {
      const r = mode === "ask" ? await api.ask(q.trim()) : await api.evaluateExternal(q.trim(), answer.trim());
      setTurns((t) => [...t, r]);
      setSelected(turns.length);
      setQuestion(""); if (mode === "external") setAnswer("");
    } catch (e) { setError(e); } finally { setBusy(false); }
  };

  const cur = selected >= 0 ? turns[selected] : null;

  return (
    <>
      <PageHeader title="RAG Playground" subtitle="Ask questions about your documents. Every answer is retrieved, generated and evaluated; retrieved evidence is shown separately from generated content." />
      <ErrorBox error={error} />
      <div className="grid gap-6 xl:grid-cols-5">
        <div className="xl:col-span-2">
          <Card bodyClass="p-0">
            <div className="flex border-b border-slate-100 p-1.5">
              {([["ask", "Ask TrustBench", Sparkles], ["external", "Evaluate external answer", ClipboardCheck]] as const).map(([m, l, Icon]) => (
                <button key={m} onClick={() => setMode(m)}
                  className={`flex flex-1 items-center justify-center gap-1.5 rounded-md px-3 py-2 text-xs font-medium ${mode === m ? "bg-navy-800 text-white" : "text-slate-600 hover:bg-slate-100"}`}>
                  <Icon className="h-3.5 w-3.5" />{l}
                </button>
              ))}
            </div>
            <div className="h-[460px] space-y-4 overflow-y-auto p-4">
              {turns.length === 0 && (
                <div className="py-6">
                  <Empty title={mode === "ask" ? "Ask a question about your documents" : "Paste an answer from your own RAG app"} icon={<Bot className="h-5 w-5" />}>
                    {mode === "ask" ? "Try one of these (sample dataset):" : "TrustBench retrieves evidence for the question and scores your answer against it."}
                  </Empty>
                  <div className="flex flex-wrap justify-center gap-2">
                    {mode === "ask" ? EXAMPLES.map((e) => (
                      <button key={e} onClick={() => submit(e)} disabled={busy}
                        className="rounded-full border border-slate-200 bg-white px-3 py-1.5 text-xs text-slate-600 hover:border-navy-300 hover:text-navy-800">{e}</button>
                    )) : (
                      <button onClick={() => { setQuestion(EXTERNAL_EXAMPLE.q); setAnswer(EXTERNAL_EXAMPLE.a); }}
                        className="rounded-full border border-slate-200 bg-white px-3 py-1.5 text-xs text-slate-600 hover:border-navy-300">Fill a hallucinated example</button>
                    )}
                  </div>
                </div>
              )}
              {turns.map((t, i) => (
                <div key={i} className={`cursor-pointer rounded-lg p-2 ${selected === i ? "bg-navy-50/70 ring-1 ring-navy-100" : "hover:bg-slate-50"}`} onClick={() => setSelected(i)}>
                  <div className="flex gap-2">
                    <div className="flex h-6 w-6 flex-none items-center justify-center rounded-full bg-slate-200"><User className="h-3.5 w-3.5 text-slate-600" /></div>
                    <p className="pt-0.5 text-sm font-medium text-slate-800">{t.question}</p>
                  </div>
                  <div className="mt-2 flex gap-2">
                    <div className="flex h-6 w-6 flex-none items-center justify-center rounded-full bg-navy-800"><Bot className="h-3.5 w-3.5 text-white" /></div>
                    <div className="min-w-0 flex-1">
                      <div className="mb-1 flex flex-wrap items-center gap-1.5">
                        <Pill tone={MODE_TONE[t.answer_mode]}>{t.answer_mode === "extractive" ? "Extractive · no LLM" : t.answer_mode === "ollama" ? "LLM (Ollama)" : t.answer_mode}</Pill>
                        <LabelBadge label={t.evaluation.classification.label} />
                        <span className="text-[11px] tabular-nums text-slate-500">score {pct(t.evaluation.overall_score)}</span>
                      </div>
                      <p className="whitespace-pre-line text-sm leading-relaxed text-slate-700">{t.answer}</p>
                      {t.warnings.map((w, j) => <p key={j} className="mt-1.5 flex gap-1 text-[11px] text-amber-700"><AlertTriangle className="mt-0.5 h-3 w-3 flex-none" />{w}</p>)}
                    </div>
                  </div>
                </div>
              ))}
              <div ref={endRef} />
            </div>
            <form className="space-y-2 border-t border-slate-100 p-3" onSubmit={(e) => { e.preventDefault(); submit(); }}>
              <input className={inputCls} placeholder="Ask a question…" value={question} onChange={(e) => setQuestion(e.target.value)} maxLength={1000} />
              {mode === "external" && <textarea className={`${inputCls} h-24`} placeholder="Answer to evaluate (use [1], [2] … to cite retrieved chunks)" value={answer} onChange={(e) => setAnswer(e.target.value)} maxLength={5000} />}
              <div className="flex justify-end">
                <Button type="submit" loading={busy} disabled={question.trim().length < 3 || (mode === "external" && !answer.trim())} icon={<Send className="h-4 w-4" />}>
                  {mode === "ask" ? "Ask" : "Evaluate"}
                </Button>
              </div>
            </form>
          </Card>
        </div>

        <div className="space-y-6 xl:col-span-3">
          {!cur ? (
            <Card><Empty title="Evidence and evaluation appear here" icon={<FileSearch className="h-5 w-5" />}>Select a message to inspect its retrieved chunks, claim-level checks and failure attribution.</Empty></Card>
          ) : (
            <>
              <Notice>{cur.answer_mode_description}</Notice>
              {cur.redacted_sentences.length > 0 && (
                <Notice tone="warn"><b className="flex items-center gap-1"><ShieldAlert className="h-3.5 w-3.5" />Redacted from answer context (possible prompt injection):</b>
                  {cur.redacted_sentences.map((s, i) => <span key={i} className="mt-1 block italic">“{s}”</span>)}</Notice>
              )}
              <ReliabilitySummary ev={cur.evaluation} />
              <div className="flex flex-wrap gap-2">
                {cur.evaluation_id && <Link to={`/evaluations/${cur.evaluation_id}`}><Button variant="secondary" icon={<ExternalLink className="h-4 w-4" />}>Open full evaluation #{cur.evaluation_id}</Button></Link>}
                {cur.evaluation_id && (
                  <Button variant="secondary" icon={<ClipboardCheck className="h-4 w-4" />} disabled={saved[cur.evaluation_id]}
                    onClick={async () => { try { await api.caseFromEvaluation(cur.evaluation_id!); setSaved((s) => ({ ...s, [cur.evaluation_id!]: true })); } catch (e) { setError(e); } }}>
                    {saved[cur.evaluation_id] ? "Saved as regression test" : "Save as regression test"}
                  </Button>
                )}
              </div>
              <AttributionCard ev={cur.evaluation} />
              <ClaimsTable ev={cur.evaluation} />
              <div className="grid gap-6 lg:grid-cols-2">
                <Card title="Retrieved evidence" subtitle="Untrusted document content · ranked by cosine similarity"><RetrievedList chunks={cur.retrieved} compact /></Card>
                <HallucinationCard ev={cur.evaluation} />
              </div>
            </>
          )}
        </div>
      </div>
    </>
  );
}
