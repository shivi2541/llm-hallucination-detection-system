# Project Documentation: LLM Hallucination Detection System

---

## 1. Abstract

Large Language Models (LLMs) are widely adopted for question answering, summarization, and knowledge-grounded dialogue, yet they remain prone to generating factually unsupported or contradictory statements known as **hallucinations**. This project presents the **LLM Hallucination Detection System**, an end-to-end, decoupled web platform designed to evaluate the factual faithfulness of LLM-generated outputs against trusted reference context. The system integrates three complementary verification signals: (1) transformer-based Natural Language Inference using `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`, (2) dense semantic similarity using `sentence-transformers/all-MiniLM-L6-v2` implemented directly over PyTorch and Transformers, and (3) structured claim-level LLM-as-a-Judge verification using the Google Gemini API. Component scores are mapped onto a consistent `[0, 1]` scale and aggregated via a dynamically normalized weighted risk formula $H = w_1(1 - S_{\text{nli}}) + w_2(1 - S_{\text{judge}}) + w_3(1 - S_{\text{semantic}})$ with automatic fallback when the external Gemini service is disabled or temporarily unavailable. Experimental evaluation on normalized **HaluEval QA** benchmark subsets using **Scikit-learn** demonstrates `69.5%` accuracy (`81.0%` precision, `0.621` ROC-AUC) on 200 samples with DeBERTa + MiniLM, and shows that enabling Gemini Judge improves ROC-AUC from `0.333` to `0.750` on a 10-sample comparative subset while gracefully tolerating upstream API errors.

---

## 2. Introduction

Modern transformer-based language models excel at producing fluent, contextually coherent prose, which makes factual errors difficult for human readers to spot at a glance. In safety-critical, educational, and enterprise retrieval-augmented generation (RAG) settings, unverified model generations can propagate misinformation and undermine user trust. Detecting hallucinations requires checking whether a candidate response is logically entailed by a reference passage, whether it introduces contradictory claims, and whether its semantic content aligns with the source evidence.

The **LLM Hallucination Detection System** provides both an interactive verification tool for single responses and a reproducible batch evaluation harness over the HaluEval QA benchmark, built with a FastAPI Python backend and an independent React + Vite + Tailwind CSS frontend.

---

## 3. Problem Statement

Existing hallucination detection approaches often suffer from three practical limitations:
1. **Single-Metric Blindness:** Surface-level similarity metrics (such as embedding cosine similarity) measure topical overlap rather than logical consistency; swapping a key date, person, or number keeps similarity high while completely falsifying the statement.
2. **External API Fragility:** Pure LLM-as-a-Judge pipelines depend entirely on cloud API availability, rate limits, and network latency, failing outright during transient HTTP 503 or timeout events.
3. **Lack of Transparency & Reproducibility:** Many prototype detectors hide raw component probabilities, hardcode metrics, or block browser clients during long-running dataset evaluations.

This project addresses these challenges by combining local NLI, local semantic embeddings, and optional LLM-as-a-Judge verification behind an asynchronous progress-tracked API and genuine Scikit-learn evaluation reporting.

---

## 4. Objectives

1. Implement real PyTorch inference using `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` to classify `(context, response)` pairs into `entailment`, `neutral`, and `contradiction`.
2. Implement modular semantic similarity scoring using `sentence-transformers/all-MiniLM-L6-v2` with attention-mask-aware mean pooling, L2 normalization, and cosine similarity.
3. Integrate structured LLM-as-a-Judge verification via Google Gemini API (`google-genai`) with zero hardcoded credentials and graceful fallback on API errors.
4. Formulate and implement a consistent `[0, 1]` weighted hallucination risk score with automatic active-weight renormalization.
5. Eliminate UI freezes during HaluEval batch evaluation through length-bucketed batched inference (`torch.inference_mode()`) and background job progress polling.
6. Compute and display authentic Scikit-learn evaluation metrics (`Accuracy`, `Precision`, `Recall`, `F1-score`, `ROC-AUC`, and `Confusion Matrix`) on normalized HaluEval QA data without fabricated results.

---

## 5. Literature Review Overview

Research on hallucination detection in natural language generation spans three major paradigms:
- **Natural Language Inference (NLI) Verification:** Formulating factual consistency as textual entailment between a grounding document (premise) and generated text (hypothesis). DeBERTa-v3 architectures with disentangled relative attention trained on MNLI, FEVER, and ANLI provide strong zero-shot sensitivity to contradictions.
- **Dense Semantic Similarity:** Sentence-transformer bi-encoders (such as `all-MiniLM-L6-v2`) map sentences into compact L2-normalized vector spaces where cosine similarity captures semantic relatedness at low computational cost.
- **LLM-as-a-Judge Evaluation:** Instruction-tuned frontier LLMs prompted with strict JSON schemas can decompose claims, identify unsupported facts, and provide natural-language reasoning.
- **Benchmarking with HaluEval:** Li et al. (2023) introduced **HaluEval**, a large-scale hallucination evaluation benchmark covering question answering, knowledge-grounded dialogue, and summarization, pairing ground-truth answers with LLM-generated hallucinated counterparts.

---

## 6. Existing System and Proposed System

### Existing Baseline Approaches
- Rely either solely on lexical/embedding similarity (missing subtle factual inversions) or solely on external LLM API calls (high cost, non-deterministic outages, no local fallback).
- Synchronous single-request evaluation endpoints time out or freeze the UI when processing hundreds of samples on CPU hardware.

### Proposed System
- **Hybrid Multi-Signal Architecture:** Combines local DeBERTa NLI (`S_nli`), local MiniLM semantic similarity (`S_semantic`), and optional Gemini LLM-as-a-Judge (`S_judge`).
- **Resilient Weight Renormalization:** When Gemini is disabled, unconfigured, or returns a transient 503 error, its weight drops to `0` and remaining active weights are normalized to `1.0`.
- **Non-Blocking Evaluation Engine:** Uses length-bucketed micro-batching in `torch.inference_mode()` and background job execution (`POST /api/v1/evaluate/start` + `GET /api/v1/evaluate/status/{job_id}`) with live progress updates in React.

---

## 7. System Architecture

```text
+-------------------------------------------------------------------+
|               React + Vite + Tailwind CSS Frontend                |
|  [Dashboard]   [Detection]   [Evaluation (Polling)]   [About]     |
+---------------------------------+---------------------------------+
                                  | REST JSON (VITE_API_BASE_URL)
                                  v
+-------------------------------------------------------------------+
|                    FastAPI Backend (app.main)                     |
|  GET /health   GET /api/v1/datasets   POST /api/v1/detect         |
|  POST /api/v1/evaluate   POST /api/v1/evaluate/start              |
|  GET  /api/v1/evaluate/status/{job_id}                            |
+--------+------------------------+------------------------+--------+
         |                        |                        |
         v                        v                        v
+-----------------+     +------------------+     +------------------+
| detector.py     |     | similarity.py    |     | judge.py         |
| DeBERTa-v3-base |     | all-MiniLM-L6-v2 |     | Gemini API       |
| (NLI Probabilities)   | (Mean Pool + L2) |     | (JSON Schema)    |
+--------+--------+     +--------+---------+     +--------+---------+
         |                       |                        |
         +-----------------------+------------------------+
                                 |
                                 v
+-------------------------------------------------------------------+
|                     scoring.py & Scikit-learn                     |
|  H = w1(1 - S_nli) + w2(1 - S_judge) + w3(1 - S_semantic)         |
|  Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix       |
+-------------------------------------------------------------------+
```

---

## 8. Methodology

1. **Input Acquisition:** The user (or HaluEval evaluator) supplies an optional prompt/question, a reference context, and a candidate LLM response.
2. **DeBERTa Natural Language Inference (`detector.py`):**
   - Formats the premise as `Question: <prompt>\nContext: <context>` (or `<context>` when prompt is omitted) and hypothesis as `<response>`.
   - Runs `AutoModelForSequenceClassification` under `torch.inference_mode()` and applies `softmax` over logits.
   - Computes hallucination probability $P_{\text{nli}}(\text{hall}) = P(\text{contradiction}) + 0.5 \cdot P(\text{neutral})$ and faithfulness score $S_{\text{nli}} = 1 - P_{\text{nli}}(\text{hall})$.
3. **Gemini LLM-as-a-Judge (`judge.py`):**
   - Sends the prompt, reference context, and response to the Gemini API with a structured Pydantic JSON schema (`verdict`, `hallucination_probability`, `unsupported_claims`, `reasoning`) and `temperature=0.0`.
   - Computes $S_{\text{judge}} = 1 - \text{hallucination\_probability}$.
   - If disabled, unconfigured, or failing with `JudgeServiceError`, records `status = "skipped"` or `"unavailable"` without halting execution.
4. **MiniLM Semantic Similarity (`similarity.py`):**
   - Encodes reference context and candidate response using `sentence-transformers/all-MiniLM-L6-v2`.
   - Applies attention-mask-aware mean pooling and L2 normalization, then computes cosine similarity clamped to `[0, 1]` as $S_{\text{semantic}}$.
5. **Weighted Risk Aggregation (`scoring.py`):**
   - Active weights (default $1/3$ each) are normalized to sum to $1.0$, setting $w_2 = 0$ if Gemini is inactive.
   - Computes $H = w_1(1 - S_{\text{nli}}) + w_2(1 - S_{\text{judge}}) + w_3(1 - S_{\text{semantic}})$.
6. **Classification:**
   - 3-tier UI verdict: `faithful` ($H < 0.35$), `uncertain` ($0.35 \le H < 0.60$), `hallucinated` ($H \ge 0.60$).
   - Binary Scikit-learn evaluation label: `1` (hallucinated) if $H \ge \text{threshold}$, else `0` (faithful).

---

## 9. Dataset Description

- **Source:** Official **HaluEval** benchmark (`pminervini/HaluEval`, QA subset), acquired via `datasets/download_halueval.py`.
- **Storage:** `datasets/processed/halueval_qa.jsonl`.
- **Size & Class Balance:** **10,000** normalized records derived from QA knowledge-answer pairs:
  - Faithful (`label = 0`, from `right_answer`): **4,990 samples (49.9%)**
  - Hallucinated (`label = 1`, from `hallucinated_answer`): **5,010 samples (50.1%)**
- **Record Format:** Each line stores `prompt`, `context`, `response`, `label`, and `subset`.

---

## 10. Implementation Details

- **Backend Configuration (`backend/app/config.py`):** `pydantic-settings` reads `.env` values (`DEBERTA_MODEL_NAME`, `SIMILARITY_MODEL_NAME`, `GEMINI_API_KEY`, `GEMINI_MODEL`, `DEBERTA_WEIGHT`, `GEMINI_WEIGHT`, `SEMANTIC_WEIGHT`, `HALLUCINATION_THRESHOLD`, `UNCERTAIN_THRESHOLD`, `EVAL_BATCH_SIZE`). Secrets are never hardcoded or returned by `/health`.
- **Performance Optimization (`backend/app/detector.py`, `backend/app/similarity.py`, `backend/app/main.py`):**
  - Replaced sequential per-sample model calls during evaluation with `predict_batch()` and `score_batch()` inside `torch.inference_mode()`.
  - Implemented **length-bucketed micro-batching** (sorting samples by text length within batches of `4` on CPU / `16` on GPU while restoring original index order), reducing 20-sample CPU runtime from `112.18s` (unsorted batch 16) to `51.88s` (`53.80s` end-to-end via API).
  - Deduplicated context strings in `score_batch()` so shared contexts are encoded once.
  - Added background thread job management (`EvaluationJobManager`) with `/api/v1/evaluate/start` and `/api/v1/evaluate/status/{job_id}` so the frontend never blocks on a single long HTTP request.
- **Frontend (`frontend/src/`):** Built with React 18, Vite, and Tailwind CSS across four views (`Dashboard`, `Detection`, `Evaluation`, `About`), polling job progress every 750ms and clearing stale results before each new evaluation run.

---

## 11. Experimental Results

All experiments below were executed on the actual hardware (`torch 2.14.1+cpu`, 12 PyTorch threads, no CUDA GPU) against `datasets/processed/halueval_qa.jsonl` at **threshold = `0.6`**.

> **Evaluation vs. Model Fine-Tuning Note:** All metrics reported in this section reflect **zero-shot inference evaluation** using the pre-trained `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` NLI model and `sentence-transformers/all-MiniLM-L6-v2` embeddings (plus Gemini API when enabled). **No model was trained or fine-tuned on the 20, 50, 100, or 200 HaluEval evaluation samples** (nor on the 1,000-sample split). Fine-tuning `microsoft/deberta-v3-base` is documented separately as an optional future/offline workflow in `notebooks/halueval_deberta_evaluation.ipynb`.

### 11.1 Primary 200-Sample Benchmark (`MiniLM: Enabled`, `Gemini: Disabled`, `Threshold: 0.6`)

- **Accuracy:** `69.5%` (`0.6950`)
- **Precision:** `81.0%` (`0.8103`)
- **Recall:** `48.5%` (`0.4845`)
- **F1-Score:** `60.6%` (`0.6065`)
- **ROC-AUC:** `0.621` (`0.6213`)
- **Confusion Matrix (`[[TN, FP], [FN, TP]]`):** `[[92, 11], [50, 47]]` (`103` faithful / `97` hallucinated)

### 11.2 Progressive HaluEval QA Benchmark (`20`, `50`, `100`, `200` Samples — DeBERTa + MiniLM, Gemini Disabled, `Threshold = 0.6`)

| Sample Limit | Elapsed Time | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Confusion Matrix `[[TN, FP], [FN, TP]]` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 20 | 53.80s | 75.0% | 100.0% | 44.4% | 61.5% | 0.707 | `[[11, 0], [5, 4]]` |
| 50 | 124.83s | 64.0% | 76.9% | 40.0% | 52.6% | 0.531 | `[[22, 3], [15, 10]]` |
| 100 | 248.17s | 64.0% | 76.9% | 40.0% | 52.6% | 0.532 | `[[44, 6], [30, 20]]` |
| **200** | **597.78s** | **69.5%** | **81.0%** | **48.5%** | **60.6%** | **0.621** | **`[[92, 11], [50, 47]]`** |

### 11.3 Fair Comparison: Gemini Judge OFF vs. ON (10 Identical Samples, `threshold = 0.6`, MiniLM Enabled)

| Configuration | Elapsed Time | Gemini Success / Fail | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Confusion Matrix |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Gemini OFF (`DeBERTa + MiniLM`) | 24.89s | 0 / 0 | 0.7000 | 1.0000 | 0.2500 | 0.4000 | 0.3333 | `[[6, 0], [3, 1]]` |
| Gemini ON (`DeBERTa + MiniLM + Gemini`) | 222.06s | 9 / 1 | 0.7000 | 1.0000 | 0.2500 | 0.4000 | **0.7500** | `[[6, 0], [3, 1]]` |

*Observation:* On sample #7 where Gemini failed transiently, the backend logged a warning, set `w2 = 0`, re-normalized DeBERTa + MiniLM weights, and completed the evaluation without crashing. Adding Gemini improved ROC-AUC from `0.3333` to `0.7500` by lowering false-alarm risk scores on short faithful answers (`0.40–0.45` → `0.27–0.30`) and raising risk scores on subtle hallucinations (`0.30–0.35` → `0.53–0.57`).

### 11.4 Reproducible Stratified 80:20 Split Study (1,000 Stratified Samples, `seed = 42`, Gemini Disabled)

Using `notebooks/evaluate_halueval_split.py` (`800` validation samples for balanced-accuracy threshold selection, `200` strictly held-out test samples):

| Pipeline Mode | Selected Val Threshold | Val Accuracy / F1 / ROC-AUC | Held-Out Test Acc | Precision | Recall | F1-Score | ROC-AUC | Held-Out CM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Combined (`DeBERTa 0.5 + MiniLM 0.5`) | 0.55 | 0.6638 / 0.5906 / 0.6237 | 0.7350 | 0.8615 | 0.5600 | 0.6788 | 0.6816 | `[[91, 9], [44, 56]]` |
| DeBERTa NLI-Only Comparison | 0.50 | 0.7350 / 0.6718 / 0.7463 | 0.7750 | 0.9365 | 0.5900 | 0.7239 | 0.7975 | `[[96, 4], [41, 59]]` |

### 11.5 Automated Test Suite Verification
- **Backend (`pytest tests/ -v`):** `39 passed` (unit and API integration tests; external model/API calls stubbed in offline unit tests).
- **Frontend (`npm test`):** `2 passed` (`App.test.jsx`).
- **Frontend Production Build (`npm run build`):** Built cleanly into `frontend/dist/`.

---

## 12. Confusion Matrix Explanation

For the 200-sample HaluEval QA evaluation (`DeBERTa + MiniLM`, Gemini disabled, `threshold = 0.60`, `103` faithful / `97` hallucinated):

$$\text{Confusion Matrix} = \begin{bmatrix} \text{TN} = 92 & \text{FP} = 11 \\ \text{FN} = 50 & \text{TP} = 47 \end{bmatrix}$$

- **True Negatives (TN = 92):** Faithful responses correctly classified as faithful (`89.3%` specificity).
- **False Positives (FP = 11):** Faithful responses flagged as hallucinated (`precision = 47 / (47 + 11) = 81.03%`).
- **False Negatives (FN = 50):** Hallucinated responses missed at `threshold = 0.60` (`recall = 47 / (47 + 50) = 48.45%`), largely because (a) equal `0.5` MiniLM weight pulls risk down when an entity-swapped hallucination shares high vocabulary overlap with the passage, and (b) `neutral` NLI predictions contribute `0.5` rather than `1.0`.
- **True Positives (TP = 47):** Hallucinated responses correctly caught.

---

## 13. Limitations

1. **General-Purpose Zero-Shot NLI Model:** `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` is pre-trained on general NLI corpora (MNLI, FEVER, ANLI) and **not** fine-tuned directly on HaluEval binary hallucination labels. As a result, subtle factual errors or incomplete QA responses are frequently classified as `neutral` rather than `contradiction`.
2. **Semantic Similarity Limitations:** `all-MiniLM-L6-v2` measures topical similarity rather than factual truth. Entity-swapped hallucinations retain high cosine similarity with the reference passage, whereas short faithful entity answers (e.g., `"Delhi"`) can yield low cosine similarity against multi-sentence contexts, lowering combined ROC-AUC (`0.621` on 200 samples) when MiniLM is weighted equally (`0.5`) without Gemini.
3. **Low Recall (`48.5%` on 200 Samples at `Threshold = 0.6`):** Although precision is strong (`81.0%`), `50` of `97` hallucinated responses were classified as faithful (`FN = 50`). This stems from two design behaviors: `neutral` NLI predictions contribute `0.5` risk (below `0.6`), and with Gemini disabled, MiniLM's `0.5` weight lowers $H$ whenever lexical/topical overlap with the context is high.
4. **CPU Hardware Bottleneck:** Running DeBERTa-v3-base on CPU (`torch 2.14.1+cpu`) requires ~2.5–3.0 seconds per sample (`597.78s` for 200 samples), so 20–50 samples are recommended for interactive live demonstrations.
5. **External Gemini Latency & Rate Limits:** Batch evaluation with Gemini enabled makes sequential external API requests, increasing runtime and exposing runs to transient API throttling or 503 errors.

---

## 14. Future Enhancements

1. Fine-tune `microsoft/deberta-v3-base` directly on HaluEval train splits using `notebooks/halueval_deberta_evaluation.ipynb` and deploy via `CHECKPOINT_PATH`.
2. Enable CUDA GPU acceleration or export DeBERTa-v3-base to ONNX / INT8 quantized weights for sub-second batch evaluations.
3. Add sentence-level claim splitting so NLI and semantic similarity evaluate individual atomic claims against supporting passage sentences.
4. Persist evaluation runs and detection history in SQLite/PostgreSQL across server restarts.

---

## 15. Conclusion

The **LLM Hallucination Detection System** delivers a complete, transparent, and testable full-stack solution for detecting hallucinations in LLM outputs. By integrating DeBERTa-v3-base NLI, MiniLM semantic similarity, and Google Gemini LLM-as-a-Judge with normalized risk fusion, background job progress tracking, and authentic Scikit-learn evaluation on HaluEval QA, the system avoids brittle single-model heuristics and provides verifiable metrics suitable for academic evaluation and demonstration.

---

## 16. References

1. Li, J., Cheng, X., Zhao, W. X., Nie, J.-Y., & Wen, J.-R. (2023). *HaluEval: A Large-Scale Hallucination Evaluation Benchmark for Large Language Models*. EMNLP 2023. Dataset: `pminervini/HaluEval` on Hugging Face.
2. He, P., Gao, J., & Chen, W. (2021). *DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing*. Model checkpoint: `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`.
3. Wang, W., Wei, F., Dong, L., Bao, H., Yang, N., & Zhou, M. (2020). *MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers*. Model: `sentence-transformers/all-MiniLM-L6-v2`.
4. Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python*. JMLR 12, pp. 2825–2830.
5. FastAPI Documentation (`https://fastapi.tiangolo.com/`) & Google GenAI Python SDK (`google-genai`).
