import { AlertTriangle, BookOpen, Database, FileText, RefreshCw, Trash2, Upload, X } from "lucide-react";
import { useRef, useState } from "react";
import { Button, Card, Empty, ErrorBox, Notice, PageHeader, Pill, Spinner } from "../components/ui";
import { api, type Chunk, type DocumentOut } from "../lib/api";
import { bytes, fmtDate } from "../lib/format";
import { useAsync } from "../lib/useAsync";

export default function KnowledgeBasePage() {
  const { data: docs, error, loading, reload } = useAsync(api.documents, []);
  const [busy, setBusy] = useState<string | null>(null);
  const [msg, setMsg] = useState<string | null>(null);
  const [opError, setOpError] = useState<unknown>(null);
  const [drag, setDrag] = useState(false);
  const [viewing, setViewing] = useState<(DocumentOut & { chunks: Chunk[] }) | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  const run = async (key: string, fn: () => Promise<string>) => {
    setBusy(key); setOpError(null); setMsg(null);
    try { setMsg(await fn()); await reload(); } catch (e) { setOpError(e); } finally { setBusy(null); }
  };

  const upload = (files: File[]) => files.length && run("upload", async () => {
    const r = await api.upload(files);
    return `Indexed ${r.uploaded.length} file(s).` + (r.errors.length ? ` Failed: ${r.errors.map((e) => `${e.filename} (${e.error})`).join("; ")}` : "");
  });

  const totalChunks = docs?.reduce((s, d) => s + d.num_chunks, 0) ?? 0;

  return (
    <>
      <PageHeader title="Knowledge Base" subtitle="Upload PDF or TXT files. Text is extracted, cleaned, split into overlapping chunks, embedded with all-MiniLM-L6-v2 and stored in a FAISS index."
        actions={<>
          <Button variant="secondary" icon={<BookOpen className="h-4 w-4" />} loading={busy === "samples"}
            onClick={() => run("samples", async () => { const r = await api.loadSamples(); return r.uploaded.length ? `Loaded ${r.uploaded.length} sample document(s).` : "All sample documents are already loaded."; })}>Load sample dataset</Button>
          <Button variant="secondary" icon={<RefreshCw className="h-4 w-4" />} loading={busy === "reindex"} disabled={!docs?.length}
            onClick={() => run("reindex", async () => { const r = await api.reindex(); return `Re-indexed ${r.documents_indexed} document(s) into ${r.total_chunks} chunks.`; })}>Re-index all</Button>
        </>} />
      <ErrorBox error={error || opError} />
      {msg && <div className="mb-4 rounded-lg border border-emerald-200 bg-emerald-50 px-3 py-2.5 text-sm text-emerald-800">{msg}</div>}

      <div
        onDragOver={(e) => { e.preventDefault(); setDrag(true); }} onDragLeave={() => setDrag(false)}
        onDrop={(e) => { e.preventDefault(); setDrag(false); upload(Array.from(e.dataTransfer.files)); }}
        className={`mb-6 flex flex-col items-center justify-center rounded-xl border-2 border-dashed px-6 py-8 text-center transition ${drag ? "border-navy-500 bg-navy-50" : "border-slate-300 bg-white"}`}>
        <div className="rounded-full bg-navy-50 p-3"><Upload className="h-5 w-5 text-navy-700" /></div>
        <p className="mt-3 text-sm font-medium text-navy-900">Drag & drop PDF or TXT files here</p>
        <p className="mt-1 text-xs text-slate-500">Max 20 MB per file · scanned PDFs without a text layer are not supported</p>
        <input ref={fileRef} type="file" multiple accept=".pdf,.txt,.md" className="hidden" onChange={(e) => { upload(Array.from(e.target.files ?? [])); e.target.value = ""; }} />
        <Button className="mt-4" loading={busy === "upload"} onClick={() => fileRef.current?.click()}>Choose files</Button>
      </div>

      <Card title={`Documents (${docs?.length ?? 0})`} subtitle={`${totalChunks} chunks indexed`} bodyClass="overflow-x-auto">
        {loading && !docs ? <Spinner /> : !docs?.length ? (
          <Empty title="No documents yet" icon={<Database className="h-5 w-5" />}>Upload files or load the bundled sample dataset (a fictional company's manuals and policies).</Empty>
        ) : (
          <table className="data">
            <thead><tr><th>Document</th><th>Status</th><th>Chunks</th><th>Size</th><th>Security</th><th>Uploaded</th><th /></tr></thead>
            <tbody>
              {docs.map((d) => (
                <tr key={d.id} className="clickable" onClick={async () => setViewing(await api.document(d.id))}>
                  <td><div className="flex items-center gap-2"><FileText className="h-4 w-4 text-slate-400" /><span className="font-medium text-slate-800">{d.filename}</span><Pill>{d.file_type.toUpperCase()}</Pill></div>
                    {d.error && <p className="mt-1 text-xs text-rose-600">{d.error}</p>}</td>
                  <td><Pill tone={d.status === "indexed" ? "emerald" : d.status === "failed" ? "rose" : "amber"}>{d.status}</Pill></td>
                  <td className="tabular-nums">{d.num_chunks}</td>
                  <td className="whitespace-nowrap text-slate-500">{bytes(d.size_bytes)}</td>
                  <td>{d.injection_flags > 0 ? <Pill tone="rose"><AlertTriangle className="h-3 w-3" />{d.injection_flags} flagged chunk(s)</Pill> : <span className="text-xs text-slate-400">No patterns found</span>}</td>
                  <td className="whitespace-nowrap text-xs text-slate-500">{fmtDate(d.created_at)}</td>
                  <td className="text-right">
                    <Button variant="danger" className="!px-2 !py-1" icon={<Trash2 className="h-3.5 w-3.5" />} loading={busy === `del${d.id}`}
                      onClick={(e) => { e.stopPropagation(); if (confirm(`Delete ${d.filename}? Its chunks are removed and the index is rebuilt.`)) run(`del${d.id}`, async () => { await api.deleteDocument(d.id); return `Deleted ${d.filename}.`; }); }}>Delete</Button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </Card>

      {viewing && (
        <div className="fixed inset-0 z-50 flex justify-end">
          <div className="absolute inset-0 bg-slate-900/30" onClick={() => setViewing(null)} />
          <div className="relative h-full w-full max-w-2xl overflow-y-auto bg-white shadow-xl">
            <div className="sticky top-0 flex items-center justify-between border-b border-slate-200 bg-white px-5 py-4">
              <div><p className="font-semibold text-navy-900">{viewing.filename}</p><p className="text-xs text-slate-500">{viewing.num_chunks} chunks · {viewing.num_chars.toLocaleString()} characters</p></div>
              <button onClick={() => setViewing(null)} aria-label="Close"><X className="h-5 w-5 text-slate-500" /></button>
            </div>
            <div className="space-y-3 p-5">
              {viewing.injection_flags > 0 && <Notice tone="warn">Chunks marked below matched prompt-injection patterns. They stay searchable (so evaluation can see them) but flagged sentences are redacted from answer context when the injection filter is on.</Notice>}
              {viewing.chunks.map((c) => (
                <div key={c.id} className={`rounded-lg border p-3 ${c.suspicious ? "border-rose-200 bg-rose-50/40" : "border-slate-200"}`}>
                  <div className="mb-1.5 flex items-center gap-2 text-xs"><span className="font-semibold text-slate-600">Chunk {c.chunk_index}</span>{c.suspicious && <Pill tone="rose">possible injection</Pill>}<span className="ml-auto text-slate-400">{c.text.length} chars</span></div>
                  <p className="whitespace-pre-line text-xs leading-relaxed text-slate-700">{c.text}</p>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </>
  );
}
