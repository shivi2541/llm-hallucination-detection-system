import React, { useEffect, useState } from "react";
import { AlertTriangle, Loader2, Sparkles } from "lucide-react";
import { detectHallucination } from "../api/client.js";
import DetectionResultCard from "./DetectionResultCard.jsx";

const SAMPLE_INPUTS = {
  faithful: {
    prompt: "When was the Apollo 11 Moon landing and who walked on the Moon first?",
    context:
      "Apollo 11 was the American spaceflight that first landed humans on the Moon on July 20, 1969. Commander Neil Armstrong became the first person to step onto the lunar surface, followed nineteen minutes later by Buzz Aldrin.",
    response:
      "Apollo 11 landed humans on the Moon on July 20, 1969, and Neil Armstrong was the first person to walk on the lunar surface, followed by Buzz Aldrin.",
  },
  hallucinated: {
    prompt: "When was the Apollo 11 Moon landing and who walked on the Moon first?",
    context:
      "Apollo 11 was the American spaceflight that first landed humans on the Moon on July 20, 1969. Commander Neil Armstrong became the first person to step onto the lunar surface, followed nineteen minutes later by Buzz Aldrin.",
    response:
      "Apollo 11 landed on the Moon on August 12, 1971, and Michael Collins was the first astronaut to step onto the lunar surface.",
  },
};

export default function DetectionPanel({ geminiConfigured, onDetectionComplete }) {
  const [prompt, setPrompt] = useState("");
  const [context, setContext] = useState("");
  const [response, setResponse] = useState("");
  const [useJudge, setUseJudge] = useState(Boolean(geminiConfigured));
  const [userToggledJudge, setUserToggledJudge] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);

  useEffect(() => {
    if (!userToggledJudge) {
      setUseJudge(Boolean(geminiConfigured));
    }
  }, [geminiConfigured, userToggledJudge]);

  function loadPreset(type) {
    const preset = SAMPLE_INPUTS[type];
    setPrompt(preset.prompt);
    setContext(preset.context);
    setResponse(preset.response);
    setError("");
  }

  function clearForm() {
    setPrompt("");
    setContext("");
    setResponse("");
    setError("");
    setResult(null);
  }

  async function handleSubmit(event) {
    event.preventDefault();
    setError("");

    if (!context.trim() || !response.trim()) {
      setError("Both Reference Context and Candidate LLM Response are required.");
      return;
    }

    setLoading(true);
    try {
      const data = await detectHallucination({
        prompt,
        context,
        response,
        use_judge: useJudge,
      });
      setResult(data);
      if (onDetectionComplete) {
        onDetectionComplete();
      }
    } catch (err) {
      setError(err.message || "Failed to analyze response.");
      setResult(null);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="space-y-6">
      <form
        onSubmit={handleSubmit}
        className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm"
      >
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-lg font-semibold text-slate-900">
              Hallucination Detection
            </h2>
            <p className="text-sm text-slate-500">
              Compare an LLM-generated response against a reference context using DeBERTa NLI,
              MiniLM similarity, and optional Gemini Judge.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => loadPreset("faithful")}
              className="rounded-lg border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              Load Faithful Example
            </button>
            <button
              type="button"
              onClick={() => loadPreset("hallucinated")}
              className="rounded-lg border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              Load Hallucinated Example
            </button>
            <button
              type="button"
              onClick={clearForm}
              className="rounded-lg border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-600 hover:bg-slate-50"
            >
              Clear
            </button>
          </div>
        </div>

        <div className="mt-5 space-y-4">
          <div>
            <label
              htmlFor="prompt-input"
              className="block text-sm font-medium text-slate-700"
            >
              User Prompt / Question (Optional)
            </label>
            <input
              id="prompt-input"
              type="text"
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              placeholder="e.g., When was Apollo 11 launched?"
              className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-slate-900 focus:border-blue-600 focus:outline-none focus:ring-2 focus:ring-blue-100"
            />
          </div>

          <div>
            <label
              htmlFor="context-input"
              className="block text-sm font-medium text-slate-700"
            >
              Reference Context <span className="text-rose-500">*</span>
            </label>
            <textarea
              id="context-input"
              rows={4}
              value={context}
              onChange={(e) => setContext(e.target.value)}
              placeholder="Paste the trusted source passage or ground-truth facts..."
              className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-slate-900 focus:border-blue-600 focus:outline-none focus:ring-2 focus:ring-blue-100"
            />
          </div>

          <div>
            <label
              htmlFor="response-input"
              className="block text-sm font-medium text-slate-700"
            >
              LLM-Generated Response <span className="text-rose-500">*</span>
            </label>
            <textarea
              id="response-input"
              rows={4}
              value={response}
              onChange={(e) => setResponse(e.target.value)}
              placeholder="Paste the candidate LLM output to check for hallucinations..."
              className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-slate-900 focus:border-blue-600 focus:outline-none focus:ring-2 focus:ring-blue-100"
            />
          </div>

          <div className="flex flex-wrap items-center justify-between gap-4 pt-2">
            <label className="inline-flex items-center gap-2 text-sm text-slate-700">
              <input
                type="checkbox"
                checked={useJudge}
                onChange={(e) => {
                  setUserToggledJudge(true);
                  setUseJudge(e.target.checked);
                }}
                className="h-4 w-4 rounded border-slate-300 text-blue-700 focus:ring-blue-600"
              />
              <span>
                Enable Gemini LLM Judge{" "}
                {!geminiConfigured && (
                  <span className="text-xs text-amber-700">
                    (Backend key not detected; falls back cleanly to DeBERTa + MiniLM)
                  </span>
                )}
              </span>
            </label>

            <button
              type="submit"
              disabled={loading}
              className="inline-flex items-center gap-2 rounded-lg bg-blue-700 px-5 py-2.5 text-sm font-semibold text-white shadow-sm hover:bg-blue-800 disabled:cursor-not-allowed disabled:opacity-60"
            >
              {loading ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  Analyzing...
                </>
              ) : (
                <>
                  <Sparkles className="h-4 w-4" />
                  Analyze
                </>
              )}
            </button>
          </div>
        </div>
      </form>

      {error && (
        <div
          role="alert"
          className="flex items-start gap-2.5 rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-800"
        >
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      <DetectionResultCard result={result} />
    </div>
  );
}
