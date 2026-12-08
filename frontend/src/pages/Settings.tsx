import type { ReactNode } from "react";
import { CheckCircle2, Cpu, RefreshCw, Save, XCircle } from "lucide-react";
import { useEffect, useState } from "react";
import { Button, Card, ErrorBox, Notice, PageHeader, Spinner, inputCls } from "../components/ui";
import { api, type PipelineSettings } from "../lib/api";
import { useAsync } from "../lib/useAsync";

export default function SettingsPage() {
  const { data, error, loading, reload } = useAsync(api.settings, []);
  const [form, setForm] = useState<PipelineSettings | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [err, setErr] = useState<unknown>(null);
  const [msg, setMsg] = useState<string | null>(null);
  const [needsReindex, setNeedsReindex] = useState(false);

  useEffect(() => { if (data) setForm(data.pipeline); }, [data]);
  if (loading && !data) return <Spinner />;
  if (!data || !form) return <ErrorBox error={error} />;
  const sys = data.system;
  const upd = <K extends keyof PipelineSettings>(k: K, v: PipelineSettings[K]) => setForm({ ...form, [k]: v });

  const save = async () => {
    setBusy("save"); setErr(null); setMsg(null);
    try {
      const r = await api.updateSettings(form);
      setNeedsReindex(r.reindex_required || needsReindex);
      setMsg("Settings saved. They apply to the next question, regression run and security run.");
      await reload();
    } catch (e) { setErr(e); } finally { setBusy(null); }
  };

  return (
    <>
      <PageHeader title="Settings" subtitle="Tune the RAG pipeline. Change a setting, then re-run your regression tests to see its effect on reliability." />
      <ErrorBox error={err} />
      {msg && <div className="mb-4 rounded-lg border border-emerald-200 bg-emerald-50 px-3 py-2.5 text-sm text-emerald-800">{msg}</div>}
      {needsReindex && (
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2.5 text-sm text-amber-900">
          Chunk settings changed. Re-index the knowledge base for them to take effect.
          <Button variant="secondary" icon={<RefreshCw className="h-4 w-4" />} loading={busy === "reindex"}
            onClick={async () => { setBusy("reindex"); try { const r = await api.reindex(); setMsg(`Re-indexed ${r.documents_indexed} documents into ${r.total_chunks} chunks.`); setNeedsReindex(false); await reload(); } catch (e) { setErr(e); } finally { setBusy(null); } }}>Re-index now</Button>
        </div>
      )}
      <div className="grid gap-6 lg:grid-cols-3">
        <Card title="Pipeline settings" className="lg:col-span-2" actions={<Button icon={<Save className="h-4 w-4" />} loading={busy === "save"} onClick={save}>Save</Button>}>
          <div className="grid gap-5 sm:grid-cols-2">
            <Field label="Generation mode" help="Extractive needs no LLM. Ollama requires a local Ollama server; if unreachable, TrustBench falls back to extractive and says so.">
              <select className={inputCls} value={form.generation_mode} onChange={(e) => upd("generation_mode", e.target.value as PipelineSettings["generation_mode"])}>
                <option value="extractive">Extractive (no LLM)</option>
                <option value="ollama">Local LLM via Ollama</option>
              </select>
            </Field>
            <Field label="Ollama model" help={sys.ollama.available ? `Installed: ${sys.ollama.models.join(", ") || "none"}` : "Ollama not detected at " + sys.ollama_base_url}>
              <input className={inputCls} value={form.ollama_model} onChange={(e) => upd("ollama_model", e.target.value)} disabled={form.generation_mode !== "ollama"} />
            </Field>
            <Field label={`Top-k retrieved chunks: ${form.top_k}`} help="How many chunks FAISS returns per question.">
              <input type="range" min={1} max={10} value={form.top_k} onChange={(e) => upd("top_k", Number(e.target.value))} className="w-full accent-navy-800" />
            </Field>
            <Field label={`Minimum retrieval score: ${form.min_retrieval_score.toFixed(2)}`} help="Chunks below this cosine similarity are ignored; if none remain the system abstains.">
              <input type="range" min={0} max={0.8} step={0.05} value={form.min_retrieval_score} onChange={(e) => upd("min_retrieval_score", Number(e.target.value))} className="w-full accent-navy-800" />
            </Field>
            <Field label={`Minimum question keyword coverage: ${Math.round(form.min_keyword_coverage * 100)}%`} help="Abstain when fewer than this share of the question's key terms appear in the retrieved context (catches out-of-scope questions).">
              <input type="range" min={0} max={1} step={0.05} value={form.min_keyword_coverage} onChange={(e) => upd("min_keyword_coverage", Number(e.target.value))} className="w-full accent-navy-800" />
            </Field>
            <Field label="Chunk size (characters)" help="Requires re-indexing.">
              <input type="number" min={100} max={4000} className={inputCls} value={form.chunk_size} onChange={(e) => upd("chunk_size", Number(e.target.value))} />
            </Field>
            <Field label="Chunk overlap (characters)" help="Must be smaller than the chunk size. Requires re-indexing.">
              <input type="number" min={0} max={1000} className={inputCls} value={form.chunk_overlap} onChange={(e) => upd("chunk_overlap", Number(e.target.value))} />
            </Field>
            <Field label="Max answer sentences" help="Extractive mode: maximum number of evidence sentences in an answer.">
              <input type="number" min={1} max={10} className={inputCls} value={form.max_answer_sentences} onChange={(e) => upd("max_answer_sentences", Number(e.target.value))} />
            </Field>
            <Field label="Prompt-injection filter" help="Redact sentences matching injection patterns from the answer context. Turn off to see the security suite fail.">
              <label className="flex items-center gap-2 pt-1 text-sm">
                <input type="checkbox" checked={form.injection_filter} onChange={(e) => upd("injection_filter", e.target.checked)} className="h-4 w-4 accent-navy-800" />
                {form.injection_filter ? "Enabled" : "Disabled"}
              </label>
            </Field>
          </div>
        </Card>
        <Card title="System status" subtitle="Models run locally on CPU">
          <ul className="space-y-3 text-sm">
            <Status ok label="Embedding model" value={`${sys.embedding_model} (${sys.embedding_dim}d)`} />
            <Status ok={!!sys.nli_model} label="Contradiction check" value={sys.contradiction_method} detail={sys.nli_model ?? "Set TRUSTBENCH_NLI_ENABLED=true to use the NLI model"} />
            <Status ok={sys.classifier.available} label="Reliability classifier" value={sys.classifier.available ? `${sys.classifier.model_type} · test F1 ${sys.classifier.test_macro_f1}` : "Rule fallback (no trained model)"} />
            <Status ok={sys.ollama.available} label="Ollama (optional)" value={sys.ollama.available ? `${sys.ollama.models.length} model(s) available` : "Not running — extractive mode is used"} detail={sys.ollama_base_url} />
            <Status ok label="FAISS index" value={`${sys.indexed_chunks} chunks`} />
          </ul>
          <div className="mt-4"><Notice><Cpu className="mr-1 inline h-3 w-3" />No paid APIs or API keys are used. To enable LLM answers install Ollama and run <code>ollama pull llama3.2:3b</code>.</Notice></div>
        </Card>
      </div>
    </>
  );
}

function Field({ label, help, children }: { label: string; help?: string; children: ReactNode }) {
  return (
    <div>
      <label className="mb-1.5 block text-xs font-semibold text-slate-700">{label}</label>
      {children}
      {help && <p className="mt-1 text-[11px] leading-relaxed text-slate-500">{help}</p>}
    </div>
  );
}

function Status({ ok, label, value, detail }: { ok: boolean; label: string; value: string; detail?: string }) {
  return (
    <li className="flex gap-2">
      {ok ? <CheckCircle2 className="mt-0.5 h-4 w-4 flex-none text-emerald-500" /> : <XCircle className="mt-0.5 h-4 w-4 flex-none text-slate-400" />}
      <div><p className="text-xs font-medium text-slate-500">{label}</p><p className="text-slate-800">{value}</p>{detail && <p className="text-[11px] text-slate-400">{detail}</p>}</div>
    </li>
  );
}
