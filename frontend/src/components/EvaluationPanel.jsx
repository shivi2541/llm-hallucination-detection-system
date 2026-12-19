import React, { useCallback, useEffect, useRef, useState } from "react";
import { AlertTriangle, BarChart3, Loader2, Play, RefreshCw } from "lucide-react";
import {
  fetchDatasets,
  fetchEvaluationStatus,
  startDatasetEvaluation,
} from "../api/client.js";
import StatusBadge from "./StatusBadge.jsx";

const SAMPLE_PRESETS = [20, 50, 100, 200];

function MetricBox({ label, value }) {
  return (
    <div className="rounded-lg border border-slate-200 bg-slate-50 p-4">
      <p className="text-xs font-medium uppercase tracking-wide text-slate-500">{label}</p>
      <p className="mt-1 text-2xl font-bold text-slate-900">{value}</p>
    </div>
  );
}

function MetricsBarChart({ metrics }) {
  const items = [
    { label: "Accuracy", value: metrics.accuracy },
    { label: "Precision", value: metrics.precision },
    { label: "Recall", value: metrics.recall },
    { label: "F1-Score", value: metrics.f1 },
    ...(typeof metrics.roc_auc === "number"
      ? [{ label: "ROC-AUC", value: metrics.roc_auc }]
      : []),
  ];

  return (
    <div className="rounded-lg border border-slate-200 bg-slate-50/70 p-4">
      <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-600">
        Classification Metrics Overview
      </h4>
      <div className="mt-4 space-y-3">
        {items.map((item) => {
          const pct = Math.max(0, Math.min(100, item.value * 100));
          return (
            <div key={item.label}>
              <div className="flex justify-between text-xs font-medium text-slate-700">
                <span>{item.label}</span>
                <span className="font-mono">{pct.toFixed(1)}%</span>
              </div>
              <div className="mt-1 h-2.5 w-full overflow-hidden rounded-full bg-slate-200">
                <div
                  className="h-full rounded-full bg-blue-700"
                  style={{ width: `${pct}%` }}
                />
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

function ConfusionMatrixCard({ matrix, supportFaithful, supportHallucinated }) {
  const tn = matrix?.[0]?.[0] ?? 0;
  const fp = matrix?.[0]?.[1] ?? 0;
  const fn = matrix?.[1]?.[0] ?? 0;
  const tp = matrix?.[1]?.[1] ?? 0;

  return (
    <div className="rounded-lg border border-slate-200 bg-slate-50/70 p-4">
      <div className="flex items-center justify-between gap-2">
        <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-600">
          Confusion Matrix
        </h4>
        <span className="text-xs text-slate-500">
          Support: {supportFaithful} Faithful / {supportHallucinated} Hallucinated
        </span>
      </div>

      <div className="mt-4 overflow-x-auto">
        <table className="w-full border-collapse text-center text-xs">
          <thead>
            <tr>
              <th className="p-2 text-left text-slate-500">Actual \ Predicted</th>
              <th className="border border-slate-200 bg-white p-2 font-semibold text-slate-700">
                Faithful (0)
              </th>
              <th className="border border-slate-200 bg-white p-2 font-semibold text-slate-700">
                Hallucinated (1)
              </th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <th className="border border-slate-200 bg-white p-2 text-left font-semibold text-slate-700">
                Faithful (0)
              </th>
              <td className="border border-slate-200 bg-emerald-50 p-3">
                <div className="text-lg font-bold text-emerald-800">{tn}</div>
                <div className="text-[11px] text-emerald-700">True Negative</div>
              </td>
              <td className="border border-slate-200 bg-rose-50/70 p-3">
                <div className="text-lg font-bold text-rose-800">{fp}</div>
                <div className="text-[11px] text-rose-700">False Positive</div>
              </td>
            </tr>
            <tr>
              <th className="border border-slate-200 bg-white p-2 text-left font-semibold text-slate-700">
                Hallucinated (1)
              </th>
              <td className="border border-slate-200 bg-amber-50/80 p-3">
                <div className="text-lg font-bold text-amber-800">{fn}</div>
                <div className="text-[11px] text-amber-700">False Negative</div>
              </td>
              <td className="border border-slate-200 bg-emerald-50 p-3">
                <div className="text-lg font-bold text-emerald-800">{tp}</div>
                <div className="text-[11px] text-emerald-700">True Positive</div>
              </td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  );
}

export default function EvaluationPanel({ geminiConfigured, onEvaluationComplete }) {
  const [datasets, setDatasets] = useState([]);
  const [selectedFile, setSelectedFile] = useState("");
  const [sampleLimit, setSampleLimit] = useState(20);
  const [threshold, setThreshold] = useState(0.6);
  const [useJudge, setUseJudge] = useState(false);
  const [useSimilarity, setUseSimilarity] = useState(true);
  const [loadingDatasets, setLoadingDatasets] = useState(true);
  const [evaluating, setEvaluating] = useState(false);
  const [jobProgress, setJobProgress] = useState(null);
  const [error, setError] = useState("");
  const [evalResult, setEvalResult] = useState(null);

  const pollTimerRef = useRef(null);
  const isMountedRef = useRef(true);

  const stopPolling = useCallback(() => {
    if (pollTimerRef.current) {
      clearTimeout(pollTimerRef.current);
      pollTimerRef.current = null;
    }
  }, []);

  useEffect(() => {
    isMountedRef.current = true;
    return () => {
      isMountedRef.current = false;
      stopPolling();
    };
  }, [stopPolling]);

  const loadDatasets = useCallback(async () => {
    setLoadingDatasets(true);
    setError("");
    try {
      const res = await fetchDatasets();
      if (!isMountedRef.current) return;
      const files = res.datasets || [];
      setDatasets(files);
      if (files.length > 0) {
        setSelectedFile((prev) =>
          files.some((f) => f.relative_path === prev) ? prev : files[0].relative_path
        );
      }
    } catch (err) {
      if (isMountedRef.current) {
        setError(err.message || "Unable to list datasets from backend.");
      }
    } finally {
      if (isMountedRef.current) {
        setLoadingDatasets(false);
      }
    }
  }, []);

  useEffect(() => {
    loadDatasets();
  }, [loadDatasets]);

  async function pollUntilDone(jobId) {
    if (!isMountedRef.current) return;
    try {
      const statusData = await fetchEvaluationStatus(jobId);
      if (!isMountedRef.current) return;

      setJobProgress(statusData);

      if (statusData.status === "completed") {
        setEvaluating(false);
        setEvalResult(statusData.result || null);
        if (statusData.result && onEvaluationComplete) {
          onEvaluationComplete(statusData.result.evaluated_count);
        }
        return;
      }

      if (statusData.status === "failed") {
        setEvaluating(false);
        setEvalResult(null);
        setError(statusData.error || statusData.message || "Evaluation failed.");
        return;
      }

      pollTimerRef.current = setTimeout(() => {
        pollUntilDone(jobId);
      }, 750);
    } catch (err) {
      if (!isMountedRef.current) return;
      setEvaluating(false);
      setEvalResult(null);
      setError(err.message || "Lost connection while polling evaluation progress.");
    }
  }

  async function handleRunEvaluation(event) {
    event.preventDefault();
    if (!selectedFile) {
      setError("Select a downloaded HaluEval dataset file first.");
      return;
    }

    const parsedLimit = Number(sampleLimit);
    const parsedThreshold = Number(threshold);
    if (!Number.isFinite(parsedLimit) || parsedLimit < 2) {
      setError("Sample limit must be at least 2.");
      return;
    }
    if (!Number.isFinite(parsedThreshold) || parsedThreshold < 0 || parsedThreshold > 1) {
      setError("Classification threshold must be between 0.0 and 1.0.");
      return;
    }

    stopPolling();
    setError("");
    setEvalResult(null);
    setEvaluating(true);
    setJobProgress({
      status: "queued",
      processed_samples: 0,
      total_samples: parsedLimit,
      progress_percent: 0,
      message: "Starting evaluation job...",
      gemini_success_count: 0,
      gemini_failure_count: 0,
      elapsed_seconds: 0,
    });

    try {
      const started = await startDatasetEvaluation({
        dataset_file: selectedFile,
        sample_limit: parsedLimit,
        threshold: parsedThreshold,
        use_judge: useJudge,
        use_similarity: useSimilarity,
      });
      if (!isMountedRef.current) return;
      setJobProgress(started);
      if (started.status === "completed" && started.result) {
        setEvaluating(false);
        setEvalResult(started.result);
        if (onEvaluationComplete) {
          onEvaluationComplete(started.result.evaluated_count);
        }
        return;
      }
      pollTimerRef.current = setTimeout(() => {
        pollUntilDone(started.job_id);
      }, 400);
    } catch (err) {
      if (!isMountedRef.current) return;
      setEvaluating(false);
      setJobProgress(null);
      setEvalResult(null);
      setError(err.message || "Evaluation failed to start.");
    }
  }

  return (
    <div className="space-y-6">
      <form
        onSubmit={handleRunEvaluation}
        className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm"
      >
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <BarChart3 className="h-5 w-5 text-blue-700" />
            <div>
              <h2 className="text-lg font-semibold text-slate-900">
                Dataset Evaluation (HaluEval + Scikit-learn)
              </h2>
              <p className="text-sm text-slate-500">
                Run batched model inference on HaluEval records and compute Scikit-learn metrics.
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={loadDatasets}
            disabled={loadingDatasets || evaluating}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-60"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loadingDatasets ? "animate-spin" : ""}`} />
            Refresh Datasets
          </button>
        </div>

        {loadingDatasets ? (
          <p className="mt-4 text-sm text-slate-500">Scanning backend datasets directory...</p>
        ) : datasets.length === 0 ? (
          <div className="mt-4 rounded-lg border border-amber-200 bg-amber-50 p-4 text-sm text-amber-800">
            No JSON/JSONL files found in <code>datasets/</code>. Download HaluEval first:
            <pre className="mt-2 overflow-x-auto rounded bg-amber-100/70 p-2 text-xs">
              python datasets/download_halueval.py --subset qa --limit 200
            </pre>
          </div>
        ) : (
          <div className="mt-5 space-y-4">
            <div className="grid gap-4 md:grid-cols-3">
              <div>
                <label
                  htmlFor="dataset-select"
                  className="block text-sm font-medium text-slate-700"
                >
                  Dataset File
                </label>
                <select
                  id="dataset-select"
                  value={selectedFile}
                  disabled={evaluating}
                  onChange={(e) => setSelectedFile(e.target.value)}
                  className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-blue-600 focus:outline-none disabled:bg-slate-100"
                >
                  {datasets.map((item) => (
                    <option key={item.relative_path} value={item.relative_path}>
                      {item.relative_path} ({Math.round(item.size_bytes / 1024)} KB)
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label
                  htmlFor="sample-limit"
                  className="block text-sm font-medium text-slate-700"
                >
                  Sample Limit
                </label>
                <input
                  id="sample-limit"
                  type="number"
                  min={2}
                  max={200}
                  disabled={evaluating}
                  value={sampleLimit}
                  onChange={(e) => setSampleLimit(e.target.value)}
                  className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-slate-900 focus:border-blue-600 focus:outline-none disabled:bg-slate-100"
                />
                <div className="mt-1.5 flex flex-wrap gap-1.5">
                  {SAMPLE_PRESETS.map((preset) => (
                    <button
                      key={preset}
                      type="button"
                      disabled={evaluating}
                      onClick={() => setSampleLimit(preset)}
                      className={`rounded border px-2 py-0.5 text-xs font-medium ${
                        Number(sampleLimit) === preset
                          ? "border-blue-600 bg-blue-50 text-blue-700"
                          : "border-slate-200 bg-white text-slate-600 hover:bg-slate-50"
                      }`}
                    >
                      {preset}
                    </button>
                  ))}
                </div>
              </div>

              <div>
                <label
                  htmlFor="threshold-input"
                  className="block text-sm font-medium text-slate-700"
                >
                  Classification Threshold
                </label>
                <input
                  id="threshold-input"
                  type="number"
                  min={0}
                  max={1}
                  step={0.05}
                  disabled={evaluating}
                  value={threshold}
                  onChange={(e) => setThreshold(e.target.value)}
                  className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-slate-900 focus:border-blue-600 focus:outline-none disabled:bg-slate-100"
                />
              </div>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-4 border-t border-slate-100 pt-4">
              <div className="flex flex-wrap items-center gap-6">
                <label className="inline-flex items-center gap-2 text-sm text-slate-700">
                  <input
                    type="checkbox"
                    checked={useSimilarity}
                    disabled={evaluating}
                    onChange={(e) => setUseSimilarity(e.target.checked)}
                    className="h-4 w-4 rounded border-slate-300 text-blue-700"
                  />
                  <span>Enable Semantic Similarity (MiniLM)</span>
                </label>

                <label className="inline-flex items-center gap-2 text-sm text-slate-700">
                  <input
                    type="checkbox"
                    checked={useJudge}
                    disabled={!geminiConfigured || evaluating}
                    onChange={(e) => setUseJudge(e.target.checked)}
                    className="h-4 w-4 rounded border-slate-300 text-blue-700 disabled:opacity-50"
                  />
                  <span>
                    Enable Gemini Judge{" "}
                    {!geminiConfigured && (
                      <span className="text-xs text-slate-500">(API key not configured)</span>
                    )}
                  </span>
                </label>
              </div>

              <button
                type="submit"
                disabled={evaluating}
                className="inline-flex items-center justify-center gap-2 rounded-lg bg-blue-700 px-5 py-2.5 text-sm font-semibold text-white hover:bg-blue-800 disabled:opacity-60"
              >
                {evaluating ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" />
                    Running Evaluation...
                  </>
                ) : (
                  <>
                    <Play className="h-4 w-4" />
                    Run Evaluation
                  </>
                )}
              </button>
            </div>
          </div>
        )}
      </form>

      {jobProgress && (evaluating || jobProgress.status === "completed") && (
        <div
          aria-live="polite"
          className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2.5">
              <span className="text-sm font-semibold text-slate-900">
                Evaluation Progress
              </span>
              <StatusBadge label={jobProgress.status} />
            </div>
            <span className="font-mono text-xs font-semibold text-slate-700">
              {jobProgress.processed_samples} / {jobProgress.total_samples} samples (
              {Number(jobProgress.progress_percent || 0).toFixed(1)}%) •{" "}
              {Number(jobProgress.elapsed_seconds || 0).toFixed(1)}s
            </span>
          </div>

          <div className="mt-3 h-2.5 w-full overflow-hidden rounded-full bg-slate-100">
            <div
              className={`h-full transition-all duration-200 ${
                jobProgress.status === "completed" ? "bg-emerald-600" : "bg-blue-700"
              }`}
              style={{
                width: `${Math.min(100, Math.max(0, Number(jobProgress.progress_percent || 0)))}%`,
              }}
            />
          </div>

          <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-600">
            <span>{jobProgress.message}</span>
            {(useJudge ||
              jobProgress.gemini_success_count > 0 ||
              jobProgress.gemini_failure_count > 0) && (
              <span>
                Gemini requests — Succeeded: {jobProgress.gemini_success_count} • Failed/Fallback:{" "}
                {jobProgress.gemini_failure_count}
              </span>
            )}
          </div>
        </div>
      )}

      {error && (
        <div
          role="alert"
          className="flex items-start gap-2.5 rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-800"
        >
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {evalResult && (
        <div className="space-y-6 rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-base font-semibold text-slate-900">
                Evaluation Results — {evalResult.evaluated_count} Samples Evaluated
              </h3>
              <p className="text-xs text-slate-500">
                Dataset: {evalResult.dataset_file} • Detector: {evalResult.detector_model} •
                Threshold: {evalResult.threshold_used} • MiniLM:{" "}
                {evalResult.similarity_enabled ? "Enabled" : "Disabled"} • Gemini Judge:{" "}
                {evalResult.judge_enabled ? "Active" : "Disabled / Fallback"}
                {typeof evalResult.elapsed_seconds === "number" &&
                  evalResult.elapsed_seconds > 0 &&
                  ` • Runtime: ${evalResult.elapsed_seconds.toFixed(2)}s`}
              </p>
              {(evalResult.gemini_success_count > 0 || evalResult.gemini_failure_count > 0) && (
                <p className="mt-1 text-xs font-medium text-slate-600">
                  Gemini Judge Breakdown: {evalResult.gemini_success_count} succeeded,{" "}
                  {evalResult.gemini_failure_count} failed/unavailable (handled via DeBERTa + MiniLM
                  fallback).
                </p>
              )}
            </div>
          </div>

          <div className="grid grid-cols-2 gap-4 md:grid-cols-5">
            <MetricBox
              label="Accuracy"
              value={`${(evalResult.metrics.accuracy * 100).toFixed(1)}%`}
            />
            <MetricBox
              label="Precision"
              value={`${(evalResult.metrics.precision * 100).toFixed(1)}%`}
            />
            <MetricBox
              label="Recall"
              value={`${(evalResult.metrics.recall * 100).toFixed(1)}%`}
            />
            <MetricBox
              label="F1-Score"
              value={`${(evalResult.metrics.f1 * 100).toFixed(1)}%`}
            />
            <MetricBox
              label="ROC-AUC"
              value={
                evalResult.metrics.roc_auc !== null
                  ? evalResult.metrics.roc_auc.toFixed(3)
                  : "N/A"
              }
            />
          </div>

          {evalResult.metrics.notes && (
            <p className="rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-800">
              {evalResult.metrics.notes}
            </p>
          )}

          <div className="grid gap-6 lg:grid-cols-2">
            <MetricsBarChart metrics={evalResult.metrics} />
            <ConfusionMatrixCard
              matrix={evalResult.metrics.confusion_matrix}
              supportFaithful={evalResult.metrics.support_faithful}
              supportHallucinated={evalResult.metrics.support_hallucinated}
            />
          </div>

          <div>
            <h4 className="mb-1 text-xs font-semibold uppercase tracking-wider text-slate-600">
              Sample Prediction Previews (First {evalResult.samples_preview.length})
            </h4>
            <p className="mb-2 text-xs text-slate-500">
              Binary Scikit-learn metrics use <strong>Predicted Class</strong> (
              <code>H &ge; {evalResult.threshold_used}</code>), while <strong>Verdict</strong> shows
              the 3-tier band (<code>Faithful &lt; 0.35</code>,{" "}
              <code>Uncertain 0.35&ndash;0.60</code>, <code>Hallucinated &ge; 0.60</code>).
            </p>
            <div className="overflow-x-auto rounded-lg border border-slate-200">
              <table className="min-w-full divide-y divide-slate-200 text-sm">
                <thead className="bg-slate-50 text-left text-xs font-semibold uppercase text-slate-500">
                  <tr>
                    <th className="px-3 py-2">#</th>
                    <th className="px-3 py-2">Prompt</th>
                    <th className="px-3 py-2">Ground Truth</th>
                    <th className="px-3 py-2">Predicted Class</th>
                    <th className="px-3 py-2">Verdict</th>
                    <th className="px-3 py-2">Risk Score (H)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 bg-white">
                  {evalResult.samples_preview.map((row) => (
                    <tr key={row.index}>
                      <td className="px-3 py-2 text-slate-500">{row.index + 1}</td>
                      <td className="max-w-md truncate px-3 py-2 text-slate-700" title={row.prompt}>
                        {row.prompt || "(no prompt)"}
                      </td>
                      <td className="px-3 py-2">
                        <StatusBadge
                          label={row.ground_truth_hallucinated === 1 ? "hallucinated" : "faithful"}
                        />
                      </td>
                      <td className="px-3 py-2">
                        <StatusBadge
                          label={row.predicted_hallucinated === 1 ? "hallucinated" : "faithful"}
                        />
                      </td>
                      <td className="px-3 py-2">
                        <StatusBadge label={row.verdict} />
                      </td>
                      <td className="px-3 py-2 font-mono text-xs text-slate-700">
                        {(row.risk_score * 100).toFixed(1)}%
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
