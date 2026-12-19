import React from "react";
import {
  Activity,
  ArrowRight,
  BarChart3,
  BookOpen,
  Cpu,
  RefreshCw,
  Scale,
  Server,
  Sparkles,
} from "lucide-react";
import { getApiBaseUrl } from "../api/client.js";

function StatusCard({ icon: Icon, title, badgeText, badgeTone, subtitle }) {
  const toneClasses = {
    green: "border-emerald-200 bg-emerald-50 text-emerald-700",
    blue: "border-blue-200 bg-blue-50 text-blue-700",
    amber: "border-amber-200 bg-amber-50 text-amber-800",
    red: "border-rose-200 bg-rose-50 text-rose-700",
    slate: "border-slate-200 bg-slate-100 text-slate-700",
  };

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
      <div className="flex items-start justify-between gap-3">
        <div className="flex items-center gap-2.5 text-slate-900">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg border border-slate-200 bg-slate-50 text-blue-700">
            <Icon className="h-4 w-4" />
          </div>
          <h3 className="text-sm font-semibold text-slate-900">{title}</h3>
        </div>
        <span
          className={`inline-flex items-center rounded-full border px-2.5 py-0.5 text-xs font-semibold ${
            toneClasses[badgeTone] || toneClasses.slate
          }`}
        >
          {badgeText}
        </span>
      </div>
      <p className="mt-3 break-words text-xs text-slate-600">{subtitle}</p>
    </div>
  );
}

export default function DashboardPanel({
  health,
  healthLoading,
  healthError,
  onRefreshHealth,
  onNavigate,
  stats,
}) {
  const apiConnected = Boolean(health && health.status === "ok");
  const backendBadge = healthLoading
    ? { text: "Checking...", tone: "slate" }
    : apiConnected
      ? { text: "Connected", tone: "green" }
      : { text: "Offline", tone: "red" };

  const debertaBadge = !health
    ? { text: "Unavailable", tone: "slate" }
    : health.deberta_loaded
      ? { text: "Loaded", tone: "green" }
      : { text: "Ready (Lazy)", tone: "blue" };

  const geminiBadge = !health
    ? { text: "Unavailable", tone: "slate" }
    : health.gemini_configured
      ? { text: "Configured", tone: "green" }
      : { text: "Not Configured", tone: "amber" };

  const minilmBadge = !health
    ? { text: "Unavailable", tone: "slate" }
    : health.similarity_loaded
      ? { text: "Loaded", tone: "green" }
      : { text: "Ready (Lazy)", tone: "blue" };

  return (
    <div className="space-y-6">
      <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="max-w-3xl">
            <p className="text-xs font-semibold uppercase tracking-wider text-blue-700">
              System Overview
            </p>
            <h2 className="mt-1 text-2xl font-bold text-slate-900">
              LLM Hallucination Detection System
            </h2>
            <p className="mt-2 text-sm leading-relaxed text-slate-600">
              A hybrid factual consistency verification platform combining DeBERTa-v3-base Natural
              Language Inference, Google Gemini LLM-as-a-Judge reasoning, and MiniLM semantic
              similarity, benchmarked on HaluEval using Scikit-learn classification metrics.
            </p>
          </div>
          <button
            type="button"
            onClick={onRefreshHealth}
            disabled={healthLoading}
            className="inline-flex items-center gap-2 rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50 disabled:opacity-60"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${healthLoading ? "animate-spin" : ""}`} />
            Refresh Status
          </button>
        </div>

        {healthError && (
          <div
            role="alert"
            className="mt-4 rounded-lg border border-rose-200 bg-rose-50 px-4 py-3 text-xs text-rose-800"
          >
            {healthError}
          </div>
        )}
      </section>

      <section aria-label="Live service and model status">
        <div className="mb-3 flex items-center justify-between">
          <h3 className="text-sm font-semibold uppercase tracking-wider text-slate-500">
            Live Backend &amp; Model Status (/health)
          </h3>
          <span className="text-xs text-slate-500">Endpoint: {getApiBaseUrl()}/health</span>
        </div>

        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <StatusCard
            icon={Server}
            title="Backend API"
            badgeText={backendBadge.text}
            badgeTone={backendBadge.tone}
            subtitle={
              apiConnected
                ? `${health.app_name} (${getApiBaseUrl()})`
                : "Backend server did not respond to /health."
            }
          />
          <StatusCard
            icon={Cpu}
            title="DeBERTa NLI Model"
            badgeText={debertaBadge.text}
            badgeTone={debertaBadge.tone}
            subtitle={health?.deberta_model || "Waiting for backend /health response."}
          />
          <StatusCard
            icon={Scale}
            title="Gemini LLM Judge"
            badgeText={geminiBadge.text}
            badgeTone={geminiBadge.tone}
            subtitle={
              health
                ? `${health.gemini_model} • ${
                    health.gemini_configured
                      ? "API key detected on backend"
                      : "Falls back to DeBERTa + MiniLM when inactive"
                  }`
                : "Waiting for backend /health response."
            }
          />
          <StatusCard
            icon={Activity}
            title="MiniLM Similarity"
            badgeText={minilmBadge.text}
            badgeTone={minilmBadge.tone}
            subtitle={health?.similarity_model || "Waiting for backend /health response."}
          />
        </div>
      </section>

      <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h3 className="text-base font-semibold text-slate-900">
              Session Evaluation Activity
            </h3>
            <p className="text-xs text-slate-500">
              Counts real API calls completed in this browser session (no fabricated telemetry).
            </p>
          </div>
        </div>

        <div className="mt-4 grid gap-4 sm:grid-cols-3">
          <div className="rounded-lg border border-slate-200 bg-slate-50 p-4">
            <p className="text-xs font-medium uppercase tracking-wide text-slate-500">
              Responses Analyzed
            </p>
            <p className="mt-1 text-2xl font-bold text-slate-900">{stats.detectionsCount}</p>
          </div>
          <div className="rounded-lg border border-slate-200 bg-slate-50 p-4">
            <p className="text-xs font-medium uppercase tracking-wide text-slate-500">
              Benchmark Runs Completed
            </p>
            <p className="mt-1 text-2xl font-bold text-slate-900">{stats.benchmarkRuns}</p>
          </div>
          <div className="rounded-lg border border-slate-200 bg-slate-50 p-4">
            <p className="text-xs font-medium uppercase tracking-wide text-slate-500">
              Total Dataset Samples Evaluated
            </p>
            <p className="mt-1 text-2xl font-bold text-slate-900">
              {stats.totalSamplesEvaluated}
            </p>
          </div>
        </div>
      </section>

      <section>
        <h3 className="mb-3 text-sm font-semibold uppercase tracking-wider text-slate-500">
          Workspace Navigation
        </h3>
        <div className="grid gap-4 md:grid-cols-3">
          <button
            type="button"
            onClick={() => onNavigate("detect")}
            className="flex flex-col justify-between rounded-xl border border-slate-200 bg-white p-5 text-left shadow-sm transition-colors hover:border-blue-300 hover:bg-blue-50/30"
          >
            <div>
              <div className="flex items-center gap-2 text-blue-700">
                <Sparkles className="h-4 w-4" />
                <span className="text-sm font-semibold text-slate-900">
                  Hallucination Detection
                </span>
              </div>
              <p className="mt-2 text-xs leading-relaxed text-slate-600">
                Verify an individual prompt, reference context, and LLM response with DeBERTa,
                MiniLM, and optional Gemini Judge.
              </p>
            </div>
            <span className="mt-4 inline-flex items-center gap-1 text-xs font-semibold text-blue-700">
              Open Detection <ArrowRight className="h-3.5 w-3.5" />
            </span>
          </button>

          <button
            type="button"
            onClick={() => onNavigate("evaluate")}
            className="flex flex-col justify-between rounded-xl border border-slate-200 bg-white p-5 text-left shadow-sm transition-colors hover:border-blue-300 hover:bg-blue-50/30"
          >
            <div>
              <div className="flex items-center gap-2 text-blue-700">
                <BarChart3 className="h-4 w-4" />
                <span className="text-sm font-semibold text-slate-900">
                  Dataset Evaluation
                </span>
              </div>
              <p className="mt-2 text-xs leading-relaxed text-slate-600">
                Run reproducible HaluEval batch benchmarks and inspect Accuracy, Precision, Recall,
                F1-score, ROC-AUC, and confusion matrix.
              </p>
            </div>
            <span className="mt-4 inline-flex items-center gap-1 text-xs font-semibold text-blue-700">
              Open Evaluation <ArrowRight className="h-3.5 w-3.5" />
            </span>
          </button>

          <button
            type="button"
            onClick={() => onNavigate("about")}
            className="flex flex-col justify-between rounded-xl border border-slate-200 bg-white p-5 text-left shadow-sm transition-colors hover:border-blue-300 hover:bg-blue-50/30"
          >
            <div>
              <div className="flex items-center gap-2 text-blue-700">
                <BookOpen className="h-4 w-4" />
                <span className="text-sm font-semibold text-slate-900">
                  About &amp; Methodology
                </span>
              </div>
              <p className="mt-2 text-xs leading-relaxed text-slate-600">
                Review the 6-stage verification pipeline, weighted risk formula, and dynamic
                fallback normalization rules.
              </p>
            </div>
            <span className="mt-4 inline-flex items-center gap-1 text-xs font-semibold text-blue-700">
              View Methodology <ArrowRight className="h-3.5 w-3.5" />
            </span>
          </button>
        </div>
      </section>
    </div>
  );
}
