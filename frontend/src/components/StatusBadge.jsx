import React from "react";

const STYLES = {
  faithful: "bg-emerald-50 text-emerald-700 border-emerald-200",
  supported: "bg-emerald-50 text-emerald-700 border-emerald-200",
  uncertain: "bg-amber-50 text-amber-700 border-amber-200",
  unverifiable: "bg-amber-50 text-amber-700 border-amber-200",
  hallucinated: "bg-rose-50 text-rose-700 border-rose-200",
  contradicted: "bg-rose-50 text-rose-700 border-rose-200",
  completed: "bg-emerald-50 text-emerald-700 border-emerald-200",
  running: "bg-blue-50 text-blue-700 border-blue-200",
  queued: "bg-slate-100 text-slate-700 border-slate-200",
  failed: "bg-rose-50 text-rose-700 border-rose-200",
  skipped: "bg-slate-100 text-slate-600 border-slate-200",
  unavailable: "bg-amber-50 text-amber-700 border-amber-200",
};

export default function StatusBadge({ label }) {
  const key = String(label || "").toLowerCase();
  const style = STYLES[key] || "bg-slate-100 text-slate-700 border-slate-200";
  return (
    <span
      className={`inline-flex items-center rounded-full border px-2.5 py-0.5 text-xs font-semibold capitalize ${style}`}
    >
      {label}
    </span>
  );
}
