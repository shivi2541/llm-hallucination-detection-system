import React from "react";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "../App.jsx";

describe("LLM Hallucination Detection UI", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  function buildFetchMock({ geminiConfigured = true, judgeUnavailable = false } = {}) {
    return vi.fn((url) => {
      if (url.endsWith("/health")) {
        return Promise.resolve({
          ok: true,
          json: () =>
            Promise.resolve({
              status: "ok",
              app_name: "LLM Hallucination Detection System",
              deberta_model: "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
              deberta_loaded: true,
              similarity_model: "sentence-transformers/all-MiniLM-L6-v2",
              similarity_loaded: true,
              gemini_configured: geminiConfigured,
              gemini_model: "gemini-2.5-flash",
            }),
        });
      }
      if (url.endsWith("/api/v1/detect")) {
        return Promise.resolve({
          ok: true,
          json: () =>
            Promise.resolve({
              detector: {
                model_name: "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
                mode: "nli",
                predicted_label: "contradiction",
                probabilities: {
                  entailment: 0.05,
                  neutral: 0.1,
                  contradiction: 0.85,
                },
                hallucination_probability: 0.9,
                faithfulness_score: 0.1,
              },
              judge: judgeUnavailable
                ? {
                    status: "unavailable",
                    model_name: "gemini-2.5-flash",
                    verdict: null,
                    hallucination_probability: null,
                    faithfulness_score: null,
                    unsupported_claims: [],
                    reasoning: null,
                    message: "Gemini unavailable: 503 UNAVAILABLE",
                  }
                : {
                    status: "completed",
                    model_name: "gemini-2.5-flash",
                    verdict: "contradicted",
                    hallucination_probability: 0.95,
                    faithfulness_score: 0.05,
                    unsupported_claims: ["Incorrect moon landing year."],
                    reasoning: "Source says 1969, response says 1971.",
                  },
              similarity: {
                model_name: "sentence-transformers/all-MiniLM-L6-v2",
                raw_cosine_similarity: 0.42,
                similarity_score: 0.42,
              },
              combined: {
                risk_score: judgeUnavailable ? 0.74 : 0.81,
                verdict: "hallucinated",
                weights_used: judgeUnavailable
                  ? { deberta: 0.5, gemini: 0.0, semantic: 0.5 }
                  : { deberta: 0.3333, gemini: 0.3333, semantic: 0.3334 },
                component_scores: judgeUnavailable
                  ? { S_nli: 0.1, S_semantic: 0.42 }
                  : { S_nli: 0.1, S_judge: 0.05, S_semantic: 0.42 },
                explanation: "Weighted combination of active components.",
              },
            }),
        });
      }
      if (url.endsWith("/api/v1/datasets")) {
        return Promise.resolve({
          ok: true,
          json: () =>
            Promise.resolve({
              datasets: [{ relative_path: "processed/halueval_qa.jsonl", size_bytes: 5699411 }],
            }),
        });
      }
      if (url.endsWith("/api/v1/evaluate/start")) {
        return Promise.resolve({
          ok: true,
          json: () =>
            Promise.resolve({
              job_id: "job-123",
              status: "queued",
              dataset_file: "processed/halueval_qa.jsonl",
              processed_samples: 0,
              total_samples: 10,
              progress_percent: 0,
              message: "Queued evaluation for 10 samples...",
              gemini_success_count: 0,
              gemini_failure_count: 0,
              elapsed_seconds: 0.0,
              error: null,
              result: null,
            }),
        });
      }
      if (url.endsWith("/api/v1/evaluate/status/job-123")) {
        return Promise.resolve({
          ok: true,
          json: () =>
            Promise.resolve({
              job_id: "job-123",
              status: "completed",
              dataset_file: "processed/halueval_qa.jsonl",
              processed_samples: 10,
              total_samples: 10,
              progress_percent: 100,
              message: "Evaluation completed in 1.2s.",
              gemini_success_count: 0,
              gemini_failure_count: 0,
              elapsed_seconds: 1.2,
              error: null,
              result: {
                dataset_file: "processed/halueval_qa.jsonl",
                evaluated_count: 10,
                threshold_used: 0.6,
                detector_model: "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
                judge_enabled: false,
                similarity_enabled: true,
                gemini_success_count: 0,
                gemini_failure_count: 0,
                elapsed_seconds: 1.2,
                metrics: {
                  accuracy: 0.8,
                  precision: 0.8,
                  recall: 0.8,
                  f1: 0.8,
                  roc_auc: 0.85,
                  confusion_matrix: [
                    [4, 1],
                    [1, 4],
                  ],
                  support_faithful: 5,
                  support_hallucinated: 5,
                  notes: null,
                },
                samples_preview: [
                  {
                    index: 0,
                    prompt: "Sample prompt",
                    ground_truth_hallucinated: 1,
                    predicted_hallucinated: 1,
                    risk_score: 0.82,
                    verdict: "hallucinated",
                  },
                ],
              },
            }),
        });
      }
      return Promise.reject(new Error(`Unexpected URL: ${url}`));
    });
  }

  it("renders dashboard health, detection with MiniLM + Gemini, evaluation, and methodology", async () => {
    vi.stubGlobal("fetch", buildFetchMock());

    render(<App />);

    // 1. Dashboard checks
    await waitFor(() => {
      expect(screen.getByText("API Connected")).toBeInTheDocument();
    });
    expect(screen.getByText("DeBERTa NLI Model")).toBeInTheDocument();
    expect(screen.getByText("Gemini LLM Judge")).toBeInTheDocument();
    expect(screen.getByText("MiniLM Similarity")).toBeInTheDocument();
    expect(screen.getByText("Configured")).toBeInTheDocument();

    // 2. Navigate to Detection
    fireEvent.click(screen.getByRole("button", { name: /^Detection$/i }));
    fireEvent.click(screen.getByRole("button", { name: /^Analyze$/i }));
    expect(screen.getByRole("alert")).toHaveTextContent(
      /Both Reference Context and Candidate LLM Response are required/i
    );

    fireEvent.click(screen.getByRole("button", { name: /load hallucinated example/i }));
    fireEvent.click(screen.getByRole("button", { name: /^Analyze$/i }));

    await waitFor(() => {
      expect(screen.getByText("81.0%")).toBeInTheDocument();
    });
    expect(screen.getByText("Incorrect moon landing year.")).toBeInTheDocument();
    expect(screen.getByText("Source says 1969, response says 1971.")).toBeInTheDocument();
    expect(screen.getByText("0.4200")).toBeInTheDocument();

    // 3. Navigate to Evaluation
    fireEvent.click(screen.getByRole("button", { name: /^Evaluation$/i }));
    await waitFor(() => {
      expect(screen.getByRole("button", { name: /run evaluation/i })).toBeInTheDocument();
    });
    fireEvent.click(screen.getByRole("button", { name: /run evaluation/i }));

    await waitFor(
      () => {
        expect(screen.getByText(/Evaluation Results — 10 Samples Evaluated/i)).toBeInTheDocument();
      },
      { timeout: 4000 }
    );
    expect(screen.getByText("0.850")).toBeInTheDocument();
    expect(screen.getByText("Confusion Matrix")).toBeInTheDocument();
    expect(screen.getByText("Sample prompt")).toBeInTheDocument();

    // 4. Navigate to About
    fireEvent.click(screen.getByRole("button", { name: /^About$/i }));
    expect(
      screen.getByText(/H = w1\(1 - S_nli\) \+ w2\(1 - S_judge\) \+ w3\(1 - S_semantic\)/i)
    ).toBeInTheDocument();
  });

  it("displays fallback notice gracefully when Gemini returns unavailable (e.g. 503)", async () => {
    vi.stubGlobal("fetch", buildFetchMock({ geminiConfigured: true, judgeUnavailable: true }));

    render(<App />);
    await waitFor(() => {
      expect(screen.getByText("API Connected")).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: /^Detection$/i }));
    fireEvent.click(screen.getByRole("button", { name: /load hallucinated example/i }));
    fireEvent.click(screen.getByRole("button", { name: /^Analyze$/i }));

    await waitFor(() => {
      expect(screen.getByText("74.0%")).toBeInTheDocument();
    });
    expect(screen.getByText(/Gemini unavailable: 503 UNAVAILABLE/i)).toBeInTheDocument();
  });
});
