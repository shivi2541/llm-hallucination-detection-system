import React from "react";
import { BookOpen, Cpu, Layers, Scale } from "lucide-react";

const PIPELINE_STEPS = [
  {
    step: 1,
    title: "Input Submission",
    description:
      "The user provides an optional prompt or question, a trusted reference context, and the candidate LLM-generated response.",
  },
  {
    step: 2,
    title: "DeBERTa Natural Language Inference",
    description:
      "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli evaluates entailment, neutral, and contradiction probabilities between the context premise and response hypothesis.",
  },
  {
    step: 3,
    title: "Gemini LLM-as-a-Judge",
    description:
      "When enabled and configured on the backend, Gemini 2.5 Flash performs structured claim-level verification, returning a verdict, risk estimate, unsupported claims, and reasoning.",
  },
  {
    step: 4,
    title: "MiniLM Semantic Similarity",
    description:
      "sentence-transformers/all-MiniLM-L6-v2 computes attention-masked mean-pooled, L2-normalized embeddings and cosine similarity between context and response as supporting evidence.",
  },
  {
    step: 5,
    title: "Weighted Risk Aggregation",
    description:
      "The scoring module converts active component signals onto a [0, 1] scale and combines them with normalized weights.",
  },
  {
    step: 6,
    title: "Final Classification",
    description:
      "The aggregated hallucination risk H is mapped to Faithful, Uncertain, or Hallucinated using calibrated decision thresholds.",
  },
];

export default function AboutPanel() {
  return (
    <div className="space-y-6">
      <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
        <div className="flex items-center gap-2.5">
          <BookOpen className="h-5 w-5 text-blue-700" />
          <h2 className="text-xl font-bold text-slate-900">
            System Architecture &amp; Methodology
          </h2>
        </div>
        <p className="mt-2 text-sm leading-relaxed text-slate-600">
          The LLM Hallucination Detection System combines local encoder-based NLI, semantic
          embedding similarity, and optional LLM-as-a-Judge verification to identify unsupported or
          contradicted statements against a reference context.
        </p>

        <div className="mt-6 grid gap-4 md:grid-cols-2">
          {PIPELINE_STEPS.map((item) => (
            <div
              key={item.step}
              className="rounded-lg border border-slate-200 bg-slate-50 p-4"
            >
              <div className="flex items-center gap-2.5">
                <span className="flex h-6 w-6 items-center justify-center rounded-full bg-slate-900 text-xs font-bold text-white">
                  {item.step}
                </span>
                <h3 className="text-sm font-semibold text-slate-900">{item.title}</h3>
              </div>
              <p className="mt-2 text-xs leading-relaxed text-slate-600">{item.description}</p>
            </div>
          ))}
        </div>
      </section>

      <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
        <div className="flex items-center gap-2.5">
          <Scale className="h-5 w-5 text-blue-700" />
          <h3 className="text-lg font-semibold text-slate-900">
            Normalized Scoring Formula
          </h3>
        </div>

        <div className="mt-4 rounded-lg border border-blue-200 bg-blue-50/60 p-4">
          <p className="font-mono text-base font-semibold text-slate-900">
            H = w1(1 - S_nli) + w2(1 - S_judge) + w3(1 - S_semantic)
          </p>
        </div>

        <div className="mt-4 grid gap-4 text-sm text-slate-700 md:grid-cols-3">
          <div className="rounded-lg border border-slate-200 p-4">
            <p className="font-semibold text-slate-900">S_nli (DeBERTa NLI)</p>
            <p className="mt-1 text-xs leading-relaxed text-slate-600">
              Faithfulness score in [0, 1] derived from NLI probabilities:
              <code className="ml-1 rounded bg-slate-100 px-1 py-0.5">
                1 - (P(contradiction) + 0.5 * P(neutral))
              </code>
              .
            </p>
          </div>
          <div className="rounded-lg border border-slate-200 p-4">
            <p className="font-semibold text-slate-900">S_judge (Gemini Judge)</p>
            <p className="mt-1 text-xs leading-relaxed text-slate-600">
              Faithfulness complement in [0, 1] from Gemini&apos;s structured risk estimate:
              <code className="ml-1 rounded bg-slate-100 px-1 py-0.5">
                1 - judge_hallucination_probability
              </code>
              .
            </p>
          </div>
          <div className="rounded-lg border border-slate-200 p-4">
            <p className="font-semibold text-slate-900">S_semantic (MiniLM)</p>
            <p className="mt-1 text-xs leading-relaxed text-slate-600">
              Clamped cosine similarity in [0, 1] between reference context and response
              embeddings, treated as supporting lexical/semantic evidence.
            </p>
          </div>
        </div>

        <div className="mt-4 rounded-lg border border-slate-200 bg-slate-50 p-4 text-xs leading-relaxed text-slate-700">
          <p className="font-semibold text-slate-900">
            Weight Normalization &amp; Graceful Fallback
          </p>
          <p className="mt-1">
            By default, all three components start with equal weights (1/3 each). If Gemini is
            disabled, unconfigured, or temporarily unavailable (for example, an upstream 503
            response), its weight <code className="rounded bg-white px-1">w2</code> is set to{" "}
            <code className="rounded bg-white px-1">0</code> and the remaining active weights are
            automatically re-normalized so that active weights always sum to{" "}
            <code className="rounded bg-white px-1">1.0</code>.
          </p>
        </div>
      </section>

      <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
        <div className="flex items-center gap-2.5">
          <Layers className="h-5 w-5 text-blue-700" />
          <h3 className="text-lg font-semibold text-slate-900">
            Benchmarking &amp; Classification Thresholds
          </h3>
        </div>
        <div className="mt-3 grid gap-4 text-xs text-slate-600 md:grid-cols-2">
          <div className="rounded-lg border border-slate-200 p-4">
            <div className="flex items-center gap-2 font-semibold text-slate-900">
              <Cpu className="h-4 w-4 text-blue-700" />
              Decision Bands (Default Thresholds)
            </div>
            <ul className="mt-2 space-y-1.5">
              <li>
                <strong className="text-emerald-700">Faithful:</strong>{" "}
                <code className="rounded bg-slate-100 px-1">H &lt; 0.35</code>
              </li>
              <li>
                <strong className="text-amber-700">Uncertain:</strong>{" "}
                <code className="rounded bg-slate-100 px-1">0.35 &le; H &lt; 0.60</code>
              </li>
              <li>
                <strong className="text-rose-700">Hallucinated:</strong>{" "}
                <code className="rounded bg-slate-100 px-1">H &ge; 0.60</code>
              </li>
            </ul>
          </div>
          <div className="rounded-lg border border-slate-200 p-4">
            <p className="font-semibold text-slate-900">HaluEval + Scikit-learn Evaluation</p>
            <p className="mt-2 leading-relaxed">
              Batch evaluations run real model inference against normalized HaluEval QA records and
              compute genuine Scikit-learn Accuracy, Precision, Recall, F1-score, ROC-AUC, and the
              2&times;2 confusion matrix without fabricated or mocked metrics.
            </p>
            <p className="mt-2 leading-relaxed text-amber-800">
              <strong>Research Limitation:</strong> The default DeBERTa checkpoint (
              <code className="rounded bg-slate-100 px-1">
                MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli
              </code>
              ) is a general-purpose NLI model rather than a checkpoint fine-tuned directly on
              HaluEval binary hallucination labels.
            </p>
          </div>
        </div>
      </section>
    </div>
  );
}
