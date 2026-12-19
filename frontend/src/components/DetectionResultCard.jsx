import React from "react";
import { Activity, AlertCircle, CheckCircle2, Cpu, Info, Scale } from "lucide-react";
import StatusBadge from "./StatusBadge.jsx";

function formatPct(value) {
  if (typeof value !== "number" || Number.isNaN(value)) return "N/A";
  return `${(value * 100).toFixed(1)}%`;
}

export default function DetectionResultCard({ result }) {
  if (!result) return null;

  const { detector, judge, similarity, combined } = result;
  const riskPercent = Math.round((combined?.risk_score ?? 0) * 100);

  const verdictStyles = {
    hallucinated: {
      border: "border-rose-200",
      panelBg: "bg-rose-50/40",
      bar: "bg-rose-600",
    },
    uncertain: {
      border: "border-amber-200",
      panelBg: "bg-amber-50/40",
      bar: "bg-amber-500",
    },
    faithful: {
      border: "border-emerald-200",
      panelBg: "bg-emerald-50/40",
      bar: "bg-emerald-600",
    },
  };

  const activeStyle = verdictStyles[combined?.verdict] || verdictStyles.faithful;
  const debertaWeight = combined?.weights_used?.deberta ?? 0;
  const geminiWeight = combined?.weights_used?.gemini ?? 0;
  const semanticWeight = combined?.weights_used?.semantic ?? 0;

  return (
    <div className="space-y-6">
      <div className={`rounded-xl border ${activeStyle.border} bg-white p-6 shadow-sm`}>
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">
              Combined Assessment
            </p>
            <div className="mt-1.5 flex items-center gap-3">
              <span className="text-3xl font-bold text-slate-900">
                {formatPct(combined.risk_score)}
              </span>
              <StatusBadge label={combined.verdict} />
            </div>
            <p className="mt-1 text-xs text-slate-500">
              Hallucination Risk Score (H) — higher values indicate greater hallucination risk.
            </p>
          </div>

          <div className="rounded-lg border border-slate-200 bg-slate-50 px-3.5 py-2.5 text-xs text-slate-600">
            <p className="font-semibold text-slate-800">Active Component Weights</p>
            <div className="mt-1 flex flex-wrap gap-x-4 gap-y-1">
              <span>DeBERTa (w1): {(debertaWeight * 100).toFixed(1)}%</span>
              <span>Gemini (w2): {(geminiWeight * 100).toFixed(1)}%</span>
              <span>MiniLM (w3): {(semanticWeight * 100).toFixed(1)}%</span>
            </div>
          </div>
        </div>

        <div className="mt-4 h-2.5 w-full overflow-hidden rounded-full bg-slate-100">
          <div
            className={`h-full transition-all duration-200 ${activeStyle.bar}`}
            style={{ width: `${riskPercent}%` }}
          />
        </div>

        <p className="mt-3 text-sm text-slate-700">{combined.explanation}</p>

        {combined.component_scores && Object.keys(combined.component_scores).length > 0 && (
          <div className="mt-4 flex flex-wrap gap-2">
            {Object.entries(combined.component_scores).map(([key, val]) => (
              <span
                key={key}
                className="inline-flex items-center rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1 font-mono text-xs text-slate-700"
              >
                {key}: {formatPct(val)}
              </span>
            ))}
          </div>
        )}
      </div>

      <div className="grid gap-6 lg:grid-cols-3">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-slate-900">
              <Cpu className="h-4 w-4 text-blue-700" />
              <h3 className="font-semibold">DeBERTa NLI</h3>
            </div>
            <StatusBadge label={detector.predicted_label} />
          </div>
          <p className="mt-1 truncate text-xs text-slate-500" title={detector.model_name}>
            {detector.model_name} ({detector.mode.toUpperCase()})
          </p>

          <div className="mt-4 space-y-2 rounded-lg bg-slate-50 p-3 text-xs">
            <div className="flex items-center justify-between">
              <span className="text-slate-600">Hallucination Risk</span>
              <span className="font-semibold text-slate-900">
                {formatPct(detector.hallucination_probability)}
              </span>
            </div>
            {typeof detector.faithfulness_score === "number" && (
              <div className="flex items-center justify-between">
                <span className="text-slate-600">NLI Faithfulness (S_nli)</span>
                <span className="font-semibold text-slate-900">
                  {formatPct(detector.faithfulness_score)}
                </span>
              </div>
            )}
          </div>

          <div className="mt-4 space-y-2.5">
            {Object.entries(detector.probabilities).map(([label, prob]) => (
              <div key={label}>
                <div className="flex justify-between text-xs font-medium text-slate-700">
                  <span className="capitalize">{label}</span>
                  <span>{formatPct(prob)}</span>
                </div>
                <div className="mt-1 h-1.5 w-full rounded-full bg-slate-100">
                  <div
                    className="h-full rounded-full bg-blue-700"
                    style={{ width: `${Math.round(prob * 100)}%` }}
                  />
                </div>
              </div>
            ))}
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-slate-900">
              <Scale className="h-4 w-4 text-blue-700" />
              <h3 className="font-semibold">Gemini LLM Judge</h3>
            </div>
            <StatusBadge label={judge.verdict || judge.status} />
          </div>
          <p className="mt-1 text-xs text-slate-500">{judge.model_name || "Gemini API"}</p>

          {judge.status === "completed" ? (
            <div className="mt-4 space-y-3 text-sm">
              <div className="space-y-1.5 rounded-lg bg-slate-50 p-3 text-xs">
                <div className="flex items-center justify-between">
                  <span className="text-slate-600">Judge Risk Estimate</span>
                  <span className="font-semibold text-slate-900">
                    {formatPct(judge.hallucination_probability)}
                  </span>
                </div>
                {typeof judge.faithfulness_score === "number" && (
                  <div className="flex items-center justify-between">
                    <span className="text-slate-600">Judge Faithfulness (S_judge)</span>
                    <span className="font-semibold text-slate-900">
                      {formatPct(judge.faithfulness_score)}
                    </span>
                  </div>
                )}
              </div>

              {judge.reasoning && (
                <div>
                  <p className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                    Explanation
                  </p>
                  <p className="mt-1 text-xs leading-relaxed text-slate-700">
                    {judge.reasoning}
                  </p>
                </div>
              )}

              <div>
                <p className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                  Unsupported / Contradicted Claims
                </p>
                {judge.unsupported_claims?.length > 0 ? (
                  <ul className="mt-1.5 space-y-1 text-xs">
                    {judge.unsupported_claims.map((claim, idx) => (
                      <li key={idx} className="flex items-start gap-2 text-rose-700">
                        <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                        <span>{claim}</span>
                      </li>
                    ))}
                  </ul>
                ) : (
                  <p className="mt-1 flex items-center gap-1.5 text-xs text-emerald-700">
                    <CheckCircle2 className="h-4 w-4" />
                    No unsupported claims detected.
                  </p>
                )}
              </div>
            </div>
          ) : (
            <div className="mt-4 rounded-lg border border-amber-200 bg-amber-50 p-3 text-xs leading-relaxed text-amber-900">
              <div className="flex items-start gap-2">
                <Info className="mt-0.5 h-4 w-4 shrink-0 text-amber-700" />
                <div>
                  <p className="font-semibold capitalize">Status: {judge.status}</p>
                  <p className="mt-1">
                    {judge.message ||
                      `Gemini Judge is ${judge.status}; weights were normalized across active components.`}
                  </p>
                </div>
              </div>
            </div>
          )}
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-slate-900">
              <Activity className="h-4 w-4 text-blue-700" />
              <h3 className="font-semibold">MiniLM Similarity</h3>
            </div>
            <StatusBadge label={similarity ? "completed" : "skipped"} />
          </div>
          <p
            className="mt-1 truncate text-xs text-slate-500"
            title={similarity?.model_name || "sentence-transformers/all-MiniLM-L6-v2"}
          >
            {similarity?.model_name || "sentence-transformers/all-MiniLM-L6-v2"}
          </p>

          {similarity ? (
            <div className="mt-4 space-y-4">
              <div className="space-y-2 rounded-lg bg-slate-50 p-3 text-xs">
                <div className="flex items-center justify-between">
                  <span className="text-slate-600">Normalized Score (S_semantic)</span>
                  <span className="font-semibold text-slate-900">
                    {formatPct(similarity.similarity_score)}
                  </span>
                </div>
                <div className="flex items-center justify-between">
                  <span className="text-slate-600">Raw Cosine Similarity</span>
                  <span className="font-mono font-semibold text-slate-900">
                    {similarity.raw_cosine_similarity.toFixed(4)}
                  </span>
                </div>
              </div>

              <div>
                <div className="flex justify-between text-xs font-medium text-slate-700">
                  <span>Semantic Alignment</span>
                  <span>{formatPct(similarity.similarity_score)}</span>
                </div>
                <div className="mt-1 h-1.5 w-full rounded-full bg-slate-100">
                  <div
                    className="h-full rounded-full bg-slate-800"
                    style={{ width: `${Math.round(similarity.similarity_score * 100)}%` }}
                  />
                </div>
                <p className="mt-2 text-xs leading-relaxed text-slate-500">
                  Measures embedding cosine alignment between the reference context and candidate
                  response as supporting evidence.
                </p>
              </div>
            </div>
          ) : (
            <div className="mt-4 rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs text-slate-600">
              Semantic similarity score was not returned for this request.
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
