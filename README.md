# LLM Hallucination Detection System

A full-stack hallucination detection and evaluation platform designed to detect factual inconsistencies in Large Language Model (LLM) outputs against trusted reference context. It combines **Hugging Face DeBERTa-v3-base NLI**, **MiniLM semantic similarity**, **Google Gemini LLM-as-a-Judge**, and **Scikit-learn** evaluation on the **HaluEval QA** benchmark.

---

## Table of Contents
- [Project Overview](#project-overview)
- [Problem Statement](#problem-statement)
- [Objectives](#objectives)
- [System Architecture](#system-architecture)
- [Technologies Used](#technologies-used)
- [Model Descriptions](#model-descriptions)
- [Dataset Details](#dataset-details)
- [Methodology & Mathematical Formula](#methodology--mathematical-formula)
- [Installation Instructions](#installation-instructions)
- [Backend & Frontend Startup Instructions](#backend--frontend-startup-instructions)
- [API Endpoints](#api-endpoints)
- [Evaluation Procedure](#evaluation-procedure)
- [Measured Experimental Results](#measured-experimental-results)
- [Limitations](#limitations)
- [Future Scope](#future-scope)

---

## Project Overview

Large Language Models frequently produce fluent, grammatically plausible text that contradicts or fabricates facts relative to a source passage ("hallucinations"). This system verifies candidate LLM responses against reference context using three complementary signals—Natural Language Inference (NLI), semantic embedding similarity, and structured LLM-as-a-Judge reasoning—and exposes both an interactive verification dashboard and a reproducible HaluEval evaluation pipeline.

## Problem Statement

Single-signal hallucination detectors have distinct failure modes:
- Lexical/semantic overlap alone cannot detect subtle factual contradictions (e.g., swapping a date or entity keeps cosine similarity high).
- LLM-only judges introduce network latency, API rate limits, and transient availability errors (e.g., HTTP 503).
- Zero-shot NLI models can miss nuanced entity swaps when statements look neutral.

There is a need for an interpretable, multi-signal detection system that fuses local NLI, embedding similarity, and LLM judging with automatic fallback and verifiable Scikit-learn evaluation.

## Objectives

1. Perform genuine transformer-based NLI inference (`DeBERTa-v3-base`) on `(context, response)` pairs without mocked predictions.
2. Implement modular sentence-embedding cosine similarity (`all-MiniLM-L6-v2`) using PyTorch and Hugging Face Transformers.
3. Integrate structured claim-level LLM-as-a-Judge verification via the Google Gemini API with environment-only secret management.
4. Combine active signals via a normalized weighted hallucination risk formula with graceful fallback when Gemini is disabled or unavailable.
5. Support reproducible, non-blocking HaluEval dataset evaluation with live progress polling and Scikit-learn classification metrics.
6. Provide a clean, responsive React + Tailwind CSS interface for live inspection, benchmarking, and methodology review.

## System Architecture

```text
llm-hallucination-detector/
├── backend/
│   ├── app/
│   │   ├── main.py          # FastAPI routes, CORS, error handlers & background eval jobs
│   │   ├── config.py        # Environment-driven settings (pydantic-settings)
│   │   ├── schemas.py       # Pydantic v2 request/response contracts
│   │   ├── detector.py      # DeBERTa-v3-base NLI single & batched inference
│   │   ├── similarity.py    # all-MiniLM-L6-v2 pooling, normalization & cosine similarity
│   │   ├── judge.py         # Google Gemini structured JSON judge client
│   │   └── scoring.py       # Normalized risk formula & Scikit-learn metrics
│   ├── requirements.txt
│   └── .env.example
├── frontend/
│   ├── src/
│   │   ├── api/client.js    # Configurable REST API client (VITE_API_BASE_URL)
│   │   ├── components/      # DashboardPanel, DetectionPanel, DetectionResultCard, EvaluationPanel, AboutPanel
│   │   └── App.jsx
│   ├── package.json
│   └── .env.example
├── datasets/
│   ├── download_halueval.py # Hugging Face HaluEval downloader & normalizer
│   ├── README.md
│   └── processed/           # Normalized JSONL files (e.g., halueval_qa.jsonl)
├── notebooks/
│   ├── evaluate_halueval_split.py       # Reproducible stratified 80:20 validation/test script
│   └── halueval_deberta_evaluation.ipynb
├── tests/                   # Pytest unit & FastAPI integration suite
├── PROJECT_REPORT.md        # Detailed B.Tech project report documentation
├── README.md
├── .gitignore
└── LICENSE
```

**Data Flow:**
`User Input (Prompt, Context, Response)` → `DeBERTa NLI` + `MiniLM Semantic Similarity` + `Optional Gemini Judge` → `Normalized Scoring (H)` → `Final Classification (Faithful / Uncertain / Hallucinated)`

## Technologies Used

- **Frontend:** React 18, Vite 5, Tailwind CSS, Lucide Icons, Vitest + React Testing Library
- **Backend:** Python 3.10, FastAPI, Uvicorn, Pydantic v2, Pydantic Settings
- **ML & NLP:** PyTorch (`torch`), Hugging Face `transformers`, `accelerate`, `sentencepiece`
- **LLM API:** `google-genai` SDK
- **Evaluation & Data:** Scikit-learn (`scikit-learn`), Hugging Face `datasets`

## Model Descriptions

| Component | Model / SDK | Role in Pipeline | Output Signal |
| :--- | :--- | :--- | :--- |
| **NLI Detector** | `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` | Evaluates logical entailment, neutrality, and contradiction between reference context and candidate response. | $S_{\text{nli}} = 1 - (P(\text{contradiction}) + 0.5 \cdot P(\text{neutral}))$ |
| **LLM-as-a-Judge** | Google Gemini API (`google-genai`, configurable `GEMINI_MODEL`, default in `.env.example`: `gemini-2.5-flash`) | Performs structured claim-level factual verification, extracts unsupported claims, and provides reasoning. | $S_{\text{judge}} = 1 - P_{\text{judge}}(\text{hallucination})$ |
| **Semantic Similarity** | `sentence-transformers/all-MiniLM-L6-v2` (via `transformers` + `torch`) | Computes attention-masked mean-pooled, L2-normalized cosine similarity between context and response as supporting evidence. | $S_{\text{semantic}} = \max(0, \cos(\mathbf{e}_{\text{context}}, \mathbf{e}_{\text{response}}))$ |

1. **NLI Backbone (`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`):**
   A general-purpose DeBERTa-v3-base model pre-trained on MNLI, FEVER-NLI, and ANLI. Evaluates `(premise = context [+ prompt], hypothesis = response)` and outputs calibrated `entailment`, `neutral`, and `contradiction` probabilities. Also supports loading a locally fine-tuned binary checkpoint via `CHECKPOINT_PATH`.
2. **Semantic Similarity (`sentence-transformers/all-MiniLM-L6-v2`):**
   Loaded directly via `transformers.AutoModel` + `torch` (no `sentence-transformers` package required). Applies attention-mask-aware mean pooling, L2 normalization, and cosine similarity between `context` and `response` embeddings as supporting evidence—not as a replacement for NLI entailment.
3. **LLM-as-a-Judge (`Google Gemini API`):**
   Configured via `GEMINI_MODEL` and `GEMINI_API_KEY` in `backend/.env` (never stored in frontend code). Uses structured JSON output (`response_schema`) to return `verdict`, `hallucination_probability`, `unsupported_claims`, and `reasoning`.

## Dataset Details

- **Benchmark:** **HaluEval QA** (`pminervini/HaluEval`, `qa_samples` / `qa`), downloaded and normalized via `datasets/download_halueval.py`.
- **Local File:** `datasets/processed/halueval_qa.jsonl` containing **10,000** normalized records (**4,990** faithful `label=0`, **5,010** hallucinated `label=1`).
- **Schema:** `{"prompt": "...", "context": "...", "response": "...", "label": 0|1, "subset": "qa"}`.

## Methodology & Mathematical Formula

Each active component produces a normalized `[0, 1]` faithfulness/similarity score:
- $S_{\text{nli}} = 1 - \big(P(\text{contradiction}) + 0.5 \cdot P(\text{neutral})\big)$
- $S_{\text{judge}} = 1 - P_{\text{judge}}(\text{hallucination})$
- $S_{\text{semantic}} = \max\big(0,\, \cos(\mathbf{e}_{\text{context}}, \mathbf{e}_{\text{response}})\big)$

The combined hallucination risk score $H \in [0, 1]$ is computed as:

$$H = w_1 (1 - S_{\text{nli}}) + w_2 (1 - S_{\text{judge}}) + w_3 (1 - S_{\text{semantic}})$$

- Default weights are equal ($w_1 = w_2 = w_3 = 1/3$).
- When Gemini is disabled, unconfigured, or temporarily unavailable (e.g., HTTP 503), $w_2$ is set to `0` and the remaining active weights are automatically re-normalized so active weights always sum to `1.0`.
- **3-Tier Verdict Thresholds:** `Faithful` ($H < 0.35$), `Uncertain` ($0.35 \le H < 0.60$), `Hallucinated` ($H \ge 0.60$).
- **Binary Evaluation Threshold:** Configurable (`default = 0.60`), predicting `1` (hallucinated) when $H \ge \text{threshold}$.

## Installation Instructions

### 1. Backend Setup
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```
Edit `backend/.env` to set `GEMINI_API_KEY` if you want Gemini Judge enabled. Never commit `.env`.

### 2. Download HaluEval Dataset (if not already present)
From `llm-hallucination-detector/`:
```powershell
.\backend\.venv\Scripts\python.exe datasets/download_halueval.py --subset qa --limit 10000
```

### 3. Frontend Setup
```powershell
cd frontend
npm install
Copy-Item .env.example .env
```
Ensure `frontend/.env` contains `VITE_API_BASE_URL=http://127.0.0.1:8000` (no API keys in frontend `.env`).

## Backend & Frontend Startup Instructions

**Terminal 1 — Start Backend (`http://127.0.0.1:8000`):**
```powershell
Set-Location "c:\Users\hp\Downloads\llm halucination detection project\llm-hallucination-detector\backend"
.\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000
```

**Terminal 2 — Start Frontend (`http://127.0.0.1:5173`):**
```powershell
Set-Location "c:\Users\hp\Downloads\llm halucination detection project\llm-hallucination-detector\frontend"
npm run dev -- --host 127.0.0.1 --port 5173
```

- **Web Application:** `http://127.0.0.1:5173`
- **Swagger / OpenAPI Docs:** `http://127.0.0.1:8000/docs`

## API Endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Backend readiness, loaded status of DeBERTa & MiniLM, and Gemini configuration status (no secrets exposed). |
| `GET` | `/api/v1/datasets` | Lists available `.json` / `.jsonl` dataset files inside `datasets/`. |
| `POST` | `/api/v1/detect` | Evaluates a single `{prompt, context, response, use_judge}` request across DeBERTa, MiniLM, and optional Gemini. |
| `POST` | `/api/v1/evaluate` | Synchronous HaluEval evaluation returning Scikit-learn metrics. |
| `POST` | `/api/v1/evaluate/start` | Starts a non-blocking background evaluation job and returns a `job_id`. |
| `GET` | `/api/v1/evaluate/status/{job_id}` | Polls live sample progress (`processed_samples`, `total_samples`, `progress_percent`, Gemini counts) and final metrics. |

## Evaluation Procedure

> **Evaluation vs. Fine-Tuning Clarification:** All evaluations reported below are **pure zero-shot inference runs** using pre-trained `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` and `sentence-transformers/all-MiniLM-L6-v2` weights. **No model was trained or fine-tuned on the 20, 50, 100, or 200 HaluEval evaluation samples** (nor on the 1,000-sample split). Fine-tuning `microsoft/deberta-v3-base` is provided separately as an optional offline workflow in `notebooks/halueval_deberta_evaluation.ipynb`.

- **Web UI:** Open **Evaluation**, select `processed/halueval_qa.jsonl`, choose a sample limit (`20`, `50`, `100`, or `200`) and threshold (`0.6`), toggle MiniLM and Gemini Judge, and click **Run Evaluation**. The UI clears previous results and polls `/api/v1/evaluate/status/{job_id}` for real-time progress.
- **Reproducible 80:20 Calibration Script (No Data Leakage):**
  ```powershell
  .\backend\.venv\Scripts\python.exe notebooks/evaluate_halueval_split.py --max-samples 1000 --batch-size 32 --seed 42
  ```

## Measured Experimental Results

All metrics below were measured on CPU (`torch 2.14.1+cpu`) using `datasets/processed/halueval_qa.jsonl` at **threshold = `0.6`**.

### 1. Highlighted 200-Sample Benchmark (`MiniLM: Enabled`, `Gemini Judge: Disabled`, `Threshold: 0.6`)

- **Accuracy:** `69.5%` (`0.695`)
- **Precision:** `81.0%` (`0.810`)
- **Recall:** `48.5%` (`0.485`)
- **F1-score:** `60.6%` (`0.606`)
- **ROC-AUC:** `0.621`
- **Confusion Matrix (`[[TN, FP], [FN, TP]]`):** `[[92, 11], [50, 47]]` (`103` faithful / `97` hallucinated)

### 2. Progressive Evaluation Comparison (`20`, `50`, `100`, `200` Samples — MiniLM Enabled, Gemini Disabled, `Threshold = 0.6`)

| Samples | Runtime (CPU) | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Confusion Matrix (`[[TN, FP], [FN, TP]]`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 20 | 53.80s | 75.0% | 100.0% | 44.4% | 61.5% | 0.707 | `[[11, 0], [5, 4]]` |
| 50 | 124.83s | 64.0% | 76.9% | 40.0% | 52.6% | 0.531 | `[[22, 3], [15, 10]]` |
| 100 | 248.17s | 64.0% | 76.9% | 40.0% | 52.6% | 0.532 | `[[44, 6], [30, 20]]` |
| **200** | **597.78s** | **69.5%** | **81.0%** | **48.5%** | **60.6%** | **0.621** | **`[[92, 11], [50, 47]]`** |

### 3. Fair Gemini OFF vs. ON Comparison (10 Identical Samples, `Threshold = 0.6`, MiniLM Enabled)

| Mode | Runtime | Gemini Counts | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Confusion Matrix |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Gemini OFF (`DeBERTa + MiniLM`) | 24.89s | 0 / 0 | 70.0% | 100.0% | 25.0% | 40.0% | 0.333 | `[[6, 0], [3, 1]]` |
| Gemini ON (`DeBERTa + MiniLM + Gemini`) | 222.06s | 9 ok, 1 failed | 70.0% | 100.0% | 25.0% | 40.0% | **0.750** | `[[6, 0], [3, 1]]` |

### 4. Stratified 80:20 Held-Out Test Split (1,000 Stratified Samples, `seed = 42`, Gemini Disabled)

| Pipeline Mode | Val Threshold | Held-Out Test Acc | Precision | Recall | F1-Score | ROC-AUC | Held-Out CM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Combined (`DeBERTa 0.5 + MiniLM 0.5`) | 0.55 | 73.5% | 86.2% | 56.0% | 67.9% | 0.682 | `[[91, 9], [44, 56]]` |
| DeBERTa NLI-Only Comparison | 0.50 | 77.5% | 93.7% | 59.0% | 72.4% | 0.798 | `[[96, 4], [41, 59]]` |

## Limitations

- **General-Purpose Zero-Shot NLI Model:** `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` was pre-trained on general NLI corpora (MNLI, FEVER, ANLI) and **not** fine-tuned on HaluEval QA binary hallucination labels. As a result, subtle QA hallucinations (such as entity swaps or partial omissions) are often scored as `neutral` rather than strong `contradiction`.
- **Semantic Similarity Blindness to Entity Swaps & Length Asymmetry:** `all-MiniLM-L6-v2` measures topical/semantic proximity, not factual truth. Entity-swapped hallucinations (e.g., wrong date or person in the same domain) still achieve high cosine similarity against the reference passage, while short faithful entity answers (e.g., `"Delhi"`) can score lower similarity against multi-sentence contexts.
- **Low Recall (`48.5%` on 200 Samples at `Threshold = 0.6`):** Although precision is high (`81.0%`, only 11 false positives), 50 of 97 hallucinated samples were missed (`FN = 50`). This occurs because (a) `neutral` NLI outputs contribute `0.5` risk rather than `1.0`, and (b) with Gemini disabled, MiniLM receives an equal `0.5` weight (`w1 = 0.5, w3 = 0.5`), so high topical similarity (`1 - S_semantic` low) pulls combined risk $H$ below `0.6`.
- **CPU Inference Latency:** Without an NVIDIA CUDA GPU, DeBERTa-v3-base runs at ~2.5–3.0 seconds per sample (`597.78s` / ~10 minutes for 200 samples), making 20–50 samples best suited for live demonstrations.
- **Gemini API Latency & Quotas:** Large batch evaluations with Gemini enabled are bounded by external API latency, rate limits, and transient 503 responses.

## Future Scope

- Fine-tuning `microsoft/deberta-v3-base` directly on HaluEval using `notebooks/halueval_deberta_evaluation.ipynb` and loading via `CHECKPOINT_PATH`.
- GPU acceleration (CUDA) or ONNX Runtime / INT8 quantization to reduce batch evaluation latency.
- Sentence-level claim decomposition before NLI and embedding scoring to prevent passage-length dilution.
- Persistent database storage (SQLite/PostgreSQL) for evaluation job history and audit logs.

Project Contributors
Kapish Kr. Srivastava (231b155@juetguna.in)
Abhishek Bhade (231b006@juetguna.in)
Shevya Singh (231b310@juetguna.in)
