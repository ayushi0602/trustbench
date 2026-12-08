import { AlertTriangle, Info, Loader2 } from "lucide-react";
import type { ButtonHTMLAttributes, ReactNode } from "react";
import { scoreColor, scoreText } from "../lib/format";

export function PageHeader({ title, subtitle, actions }: { title: string; subtitle?: string; actions?: ReactNode }) {
  return (
    <div className="mb-6 flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
      <div>
        <h1 className="text-xl font-semibold tracking-tight text-navy-900">{title}</h1>
        {subtitle && <p className="mt-1 max-w-3xl text-sm text-slate-500">{subtitle}</p>}
      </div>
      {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
    </div>
  );
}

export function Card({ title, subtitle, actions, children, className = "", bodyClass = "p-5" }: {
  title?: ReactNode; subtitle?: ReactNode; actions?: ReactNode; children: ReactNode; className?: string; bodyClass?: string;
}) {
  return (
    <section className={`rounded-xl border border-slate-200 bg-white shadow-card ${className}`}>
      {(title || actions) && (
        <header className="flex items-start justify-between gap-3 border-b border-slate-100 px-5 py-3.5">
          <div>
            {title && <h2 className="text-sm font-semibold text-navy-900">{title}</h2>}
            {subtitle && <p className="mt-0.5 text-xs text-slate-500">{subtitle}</p>}
          </div>
          {actions}
        </header>
      )}
      <div className={bodyClass}>{children}</div>
    </section>
  );
}

type BtnProps = ButtonHTMLAttributes<HTMLButtonElement> & { variant?: "primary" | "secondary" | "danger" | "ghost"; loading?: boolean; icon?: ReactNode };
export function Button({ variant = "primary", loading, icon, children, className = "", disabled, ...rest }: BtnProps) {
  const styles = {
    primary: "bg-navy-800 text-white hover:bg-navy-700 border-navy-800",
    secondary: "bg-white text-navy-800 border-slate-300 hover:bg-slate-50",
    danger: "bg-white text-rose-700 border-rose-200 hover:bg-rose-50",
    ghost: "bg-transparent text-slate-600 border-transparent hover:bg-slate-100",
  }[variant];
  return (
    <button
      {...rest}
      disabled={disabled || loading}
      className={`inline-flex items-center justify-center gap-1.5 whitespace-nowrap rounded-lg border px-3.5 py-2 text-sm font-medium transition disabled:cursor-not-allowed disabled:opacity-50 ${styles} ${className}`}
    >
      {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : icon}
      {children}
    </button>
  );
}

export function LabelBadge({ label, size = "sm" }: { label: string | null | undefined; size?: "sm" | "md" }) {
  if (!label) return <span className="text-slate-400">—</span>;
  const cls: Record<string, string> = {
    Reliable: "bg-emerald-50 text-emerald-700 ring-emerald-200",
    "Needs Review": "bg-amber-50 text-amber-700 ring-amber-200",
    Unreliable: "bg-rose-50 text-rose-700 ring-rose-200",
    passed: "bg-emerald-50 text-emerald-700 ring-emerald-200",
    needs_review: "bg-amber-50 text-amber-700 ring-amber-200",
    failed: "bg-rose-50 text-rose-700 ring-rose-200",
  };
  const text = label === "needs_review" ? "Needs review" : label === "passed" ? "Passed" : label === "failed" ? "Failed" : label;
  return (
    <span className={`inline-flex items-center whitespace-nowrap rounded-full px-2 ${size === "md" ? "py-1 text-sm" : "py-0.5 text-xs"} font-medium ring-1 ring-inset ${cls[label] ?? "bg-slate-50 text-slate-600 ring-slate-200"}`}>
      {text}
    </span>
  );
}

export function Pill({ children, tone = "slate" }: { children: ReactNode; tone?: "slate" | "navy" | "indigo" | "sky" | "rose" | "amber" | "emerald" }) {
  const t = {
    slate: "bg-slate-100 text-slate-700",
    navy: "bg-navy-100 text-navy-800",
    indigo: "bg-indigo-50 text-indigo-700",
    sky: "bg-sky-50 text-sky-700",
    rose: "bg-rose-50 text-rose-700",
    amber: "bg-amber-50 text-amber-800",
    emerald: "bg-emerald-50 text-emerald-700",
  }[tone];
  return <span className={`inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 text-[11px] font-medium ${t}`}>{children}</span>;
}

export function FailurePill({ category }: { category: string | null | undefined }) {
  if (!category) return <span className="text-xs text-slate-400">None</span>;
  const tone = ({ "Retrieval Failure": "indigo", "Evidence Failure": "sky", "Generation Failure": "rose", "Citation Failure": "amber" } as const)[category as "Retrieval Failure"] ?? "slate";
  return <Pill tone={tone}>{category}</Pill>;
}

export function ScoreBar({ label, value, help }: { label: string; value: number | undefined; help?: string }) {
  if (value === undefined || value === null) {
    return <div title={help} className="text-xs text-slate-400">{label}: not computed for this evaluation</div>;
  }
  return (
    <div title={help}>
      <div className="mb-1 flex items-center justify-between text-xs">
        <span className="text-slate-600">{label}</span>
        <span className={`font-semibold tabular-nums ${scoreText(value)}`}>{(value * 100).toFixed(0)}%</span>
      </div>
      <div className="h-1.5 rounded-full bg-slate-100">
        <div className={`h-1.5 rounded-full ${scoreColor(value)}`} style={{ width: `${Math.max(2, value * 100)}%` }} />
      </div>
    </div>
  );
}

export function Stat({ label, value, hint, icon }: { label: string; value: ReactNode; hint?: ReactNode; icon?: ReactNode }) {
  return (
    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-card">
      <div className="flex items-center justify-between">
        <p className="text-xs font-medium uppercase tracking-wide text-slate-500">{label}</p>
        {icon && <span className="text-slate-400">{icon}</span>}
      </div>
      <p className="mt-2 text-2xl font-semibold tabular-nums text-navy-900">{value}</p>
      {hint && <p className="mt-1 text-xs text-slate-500">{hint}</p>}
    </div>
  );
}

export function Spinner({ text = "Loading…" }: { text?: string }) {
  return (
    <div className="flex items-center justify-center gap-2 py-10 text-sm text-slate-500">
      <Loader2 className="h-4 w-4 animate-spin" /> {text}
    </div>
  );
}

export function ErrorBox({ error }: { error: unknown }) {
  if (!error) return null;
  const msg = error instanceof Error ? error.message : String(error);
  return (
    <div className="mb-4 flex items-start gap-2 rounded-lg border border-rose-200 bg-rose-50 px-3 py-2.5 text-sm text-rose-800">
      <AlertTriangle className="mt-0.5 h-4 w-4 flex-none" /> <span>{msg}</span>
    </div>
  );
}

export function Notice({ children, tone = "info" }: { children: ReactNode; tone?: "info" | "warn" }) {
  const c = tone === "warn" ? "border-amber-200 bg-amber-50 text-amber-900" : "border-navy-100 bg-navy-50 text-navy-800";
  return (
    <div className={`flex items-start gap-2 rounded-lg border px-3 py-2.5 text-xs leading-relaxed ${c}`}>
      {tone === "warn" ? <AlertTriangle className="mt-0.5 h-3.5 w-3.5 flex-none" /> : <Info className="mt-0.5 h-3.5 w-3.5 flex-none" />}
      <div>{children}</div>
    </div>
  );
}

export function Empty({ title, children, icon }: { title: string; children?: ReactNode; icon?: ReactNode }) {
  return (
    <div className="flex flex-col items-center justify-center px-6 py-12 text-center">
      {icon && <div className="mb-3 rounded-full bg-slate-100 p-3 text-slate-500">{icon}</div>}
      <p className="text-sm font-medium text-navy-900">{title}</p>
      {children && <div className="mt-1 max-w-md text-sm text-slate-500">{children}</div>}
    </div>
  );
}

export function Select({ value, onChange, options, className = "" }: {
  value: string; onChange: (v: string) => void; options: { value: string; label: string }[]; className?: string;
}) {
  return (
    <select value={value} onChange={(e) => onChange(e.target.value)}
      className={`rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-sm text-slate-700 focus:border-navy-500 focus:outline-none focus:ring-2 focus:ring-navy-100 ${className}`}>
      {options.map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
    </select>
  );
}

export const inputCls = "w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-800 placeholder:text-slate-400 focus:border-navy-500 focus:outline-none focus:ring-2 focus:ring-navy-100";
