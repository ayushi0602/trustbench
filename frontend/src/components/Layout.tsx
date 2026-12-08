import {
  Activity, BookOpen, FlaskConical, GitCompareArrows, LayoutDashboard, Menu, MessageSquareText, Settings,
  ShieldAlert, ShieldCheck, X, Zap,
} from "lucide-react";
import { useEffect, useState } from "react";
import { NavLink, Outlet, useLocation } from "react-router-dom";
import ErrorBoundary from "./ErrorBoundary";
import { api } from "../lib/api";

const NAV = [
  { to: "/", label: "Dashboard", icon: LayoutDashboard },
  { to: "/knowledge-base", label: "Knowledge Base", icon: BookOpen },
  { to: "/playground", label: "RAG Playground", icon: MessageSquareText },
  { to: "/evaluations", label: "Evaluation Results", icon: Activity },
  { to: "/failures", label: "Failure Analysis", icon: Zap },
  { to: "/security", label: "Security Testing", icon: ShieldAlert },
  { to: "/regression", label: "Regression Testing", icon: GitCompareArrows },
  { to: "/settings", label: "Settings", icon: Settings },
];

function useHealth() {
  const [h, setH] = useState<{ ok: boolean; chunks: number; classifier: boolean } | null>(null);
  const loc = useLocation();
  useEffect(() => {
    const check = () => {
      api.health().then((r) => setH({ ok: true, chunks: r.indexed_chunks, classifier: r.classifier })).catch(() => setH({ ok: false, chunks: 0, classifier: false }));
    };
    check();
    const t = setInterval(check, 10000);
    return () => clearInterval(t);
  }, [loc.pathname]);
  return h;
}

export default function Layout() {
  const [open, setOpen] = useState(false);
  const health = useHealth();
  const loc = useLocation();
  useEffect(() => {
    setOpen(false);
  }, [loc.pathname]);

  const sidebar = (
    <div className="flex h-full flex-col">
      <div className="flex items-center gap-2.5 px-5 py-5">
        <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-navy-800">
          <ShieldCheck className="h-4.5 w-4.5 text-emerald-400" size={18} />
        </div>
        <div>
          <p className="text-[15px] font-semibold leading-none text-navy-900">TrustBench</p>
          <p className="mt-1 text-[11px] text-slate-500">RAG reliability platform</p>
        </div>
      </div>
      <nav className="flex-1 space-y-0.5 px-3">
        {NAV.map(({ to, label, icon: Icon }) => (
          <NavLink key={to} to={to} end={to === "/"}
            className={({ isActive }) =>
              `flex items-center gap-2.5 rounded-lg px-3 py-2 text-sm transition ${isActive ? "bg-navy-800 font-medium text-white" : "text-slate-600 hover:bg-slate-100 hover:text-navy-900"}`}>
            <Icon className="h-4 w-4" /> {label}
          </NavLink>
        ))}
      </nav>
      <div className="m-3 rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs">
        <div className="flex items-center gap-2">
          <span className={`h-2 w-2 rounded-full ${health === null ? "bg-slate-300" : health.ok ? "bg-emerald-500" : "bg-rose-500"}`} />
          <span className="font-medium text-slate-700">{health === null ? "Connecting…" : health.ok ? "API connected" : "API offline"}</span>
        </div>
        {health?.ok && (
          <p className="mt-1.5 text-slate-500">
            {health.chunks} chunks indexed · {health.classifier ? "ML classifier" : "rule fallback"}
          </p>
        )}
        <a href="/docs" onClick={(e) => { e.preventDefault(); window.open("http://localhost:8000/docs", "_blank"); }}
          className="mt-1.5 inline-flex items-center gap-1 text-navy-600 hover:underline">
          <FlaskConical className="h-3 w-3" /> API docs
        </a>
      </div>
    </div>
  );

  return (
    <div className="min-h-screen bg-canvas">
      <aside className="fixed inset-y-0 left-0 z-30 hidden w-60 border-r border-slate-200 bg-white lg:block">{sidebar}</aside>
      {open && (
        <div className="fixed inset-0 z-40 lg:hidden">
          <div className="absolute inset-0 bg-slate-900/30" onClick={() => setOpen(false)} />
          <aside className="absolute inset-y-0 left-0 w-64 bg-white shadow-xl">
            <button className="absolute right-3 top-4 text-slate-500" onClick={() => setOpen(false)} aria-label="Close menu"><X className="h-5 w-5" /></button>
            {sidebar}
          </aside>
        </div>
      )}
      <div className="lg:pl-60">
        <header className="sticky top-0 z-20 flex items-center gap-3 border-b border-slate-200 bg-white/90 px-4 py-3 backdrop-blur lg:hidden">
          <button onClick={() => setOpen(true)} aria-label="Open menu"><Menu className="h-5 w-5 text-navy-800" /></button>
          <span className="font-semibold text-navy-900">TrustBench</span>
        </header>
        <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6 lg:px-8 lg:py-8">
          {health && !health.ok && (
            <div className="mb-4 rounded-lg border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800">
              The backend API is not reachable. Start it with <code className="rounded bg-white px-1">uvicorn app.main:app --port 8000</code> in <code className="rounded bg-white px-1">backend/</code>.
            </div>
          )}
          <ErrorBoundary key={loc.pathname}><Outlet /></ErrorBoundary>
        </main>
      </div>
    </div>
  );
}
