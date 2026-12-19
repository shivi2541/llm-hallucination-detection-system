"""Reproducible stratified 80:20 HaluEval QA evaluation and threshold calibration script."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

from sklearn.model_selection import train_test_split
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = PROJECT_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import Settings
from app.detector import DeBERTaDetector, compute_hallucination_probability
from app.schemas import DetectorResult, JudgeResult, SemanticSimilarityResult
from app.scoring import combine_scores, compute_classification_metrics
from app.similarity import SemanticSimilarityScorer, mean_pool_and_normalize


def load_records(dataset_path: Path, max_samples: int = 0, seed: int = 42) -> List[Dict[str, Any]]:
    """Load normalized HaluEval JSONL records, optionally stratified-subsampling."""
    rows = [
        json.loads(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if max_samples > 0 and max_samples < len(rows):
        labels = [int(r["label"]) for r in rows]
        rows, _ = train_test_split(
            rows,
            train_size=max_samples,
            random_state=seed,
            stratify=labels,
        )
    return rows


def score_batch(
    batch: List[Dict[str, Any]],
    detector: DeBERTaDetector,
    similarity: SemanticSimilarityScorer,
    settings: Settings,
) -> Tuple[List[int], List[float], List[float]]:
    """Run real batched DeBERTa NLI + MiniLM semantic similarity and compute H scores."""
    if not detector.is_loaded:
        detector.load()
    if not similarity.is_loaded:
        similarity.load()

    assert detector._tokenizer is not None and detector._model is not None and detector._device is not None
    assert detector._mode is not None
    assert similarity._tokenizer is not None and similarity._model is not None and similarity._device is not None

    premises = [
        f"Question: {r['prompt']}\nContext: {r['context']}" if r.get("prompt") else r["context"]
        for r in batch
    ]
    contexts = [r["context"] for r in batch]
    responses = [r["response"] for r in batch]

    # 1. DeBERTa NLI forward pass
    nli_enc = detector._tokenizer(
        premises,
        responses,
        padding=True,
        truncation=True,
        max_length=settings.max_seq_length,
        return_tensors="pt",
    )
    nli_enc = {k: v.to(detector._device) for k, v in nli_enc.items()}
    with torch.no_grad():
        nli_logits = detector._model(**nli_enc).logits
        nli_probs = torch.softmax(nli_logits, dim=-1).detach().cpu().tolist()

    # 2. Semantic similarity forward pass
    ctx_enc = similarity._tokenizer(
        contexts,
        padding=True,
        truncation=True,
        max_length=settings.max_seq_length,
        return_tensors="pt",
    )
    rsp_enc = similarity._tokenizer(
        responses,
        padding=True,
        truncation=True,
        max_length=settings.max_seq_length,
        return_tensors="pt",
    )
    ctx_enc = {k: v.to(similarity._device) for k, v in ctx_enc.items()}
    rsp_enc = {k: v.to(similarity._device) for k, v in rsp_enc.items()}
    with torch.no_grad():
        ctx_emb = mean_pool_and_normalize(
            similarity._model(**ctx_enc).last_hidden_state,
            ctx_enc["attention_mask"],
        )
        rsp_emb = mean_pool_and_normalize(
            similarity._model(**rsp_enc).last_hidden_state,
            rsp_enc["attention_mask"],
        )
        cos_sims = torch.sum(ctx_emb * rsp_emb, dim=1).detach().cpu().tolist()

    judge_skipped = JudgeResult(status="skipped", message="Batch evaluation without Gemini.")
    labels: List[int] = []
    h_scores: List[float] = []
    nli_only_scores: List[float] = []

    for row, probs_row, raw_cos in zip(batch, nli_probs, cos_sims):
        probabilities = {
            detector._id2label.get(idx, f"label_{idx}"): round(float(prob), 6)
            for idx, prob in enumerate(probs_row)
        }
        pred_label = max(probabilities, key=probabilities.get)
        hall_prob = compute_hallucination_probability(detector._mode, probabilities)
        det_res = DetectorResult(
            model_name=detector.model_identifier,
            mode=detector._mode,
            predicted_label=pred_label,
            probabilities=probabilities,
            hallucination_probability=hall_prob,
            faithfulness_score=round(max(0.0, min(1.0, 1.0 - hall_prob)), 6),
        )

        clamped_raw = round(max(-1.0, min(1.0, float(raw_cos))), 6)
        sim_score = round(max(0.0, min(1.0, clamped_raw)), 6)
        sim_res = SemanticSimilarityResult(
            model_name=similarity.model_identifier,
            raw_cosine_similarity=clamped_raw,
            similarity_score=sim_score,
        )

        combined = combine_scores(det_res, judge_skipped, settings, similarity=sim_res)
        labels.append(int(row["label"]))
        h_scores.append(combined.risk_score)
        nli_only_scores.append(hall_prob)

    return labels, h_scores, nli_only_scores


def select_best_threshold(y_true: List[int], y_prob: List[float]) -> Tuple[float, Dict[str, Any]]:
    """Select threshold on validation set ONLY maximizing balanced accuracy (Youden's J)."""
    candidates = [round(0.20 + 0.05 * i, 2) for i in range(13)]  # 0.20 .. 0.80
    best_thresh = candidates[0]
    best_score = -1.0
    best_metrics = None
    sweep = []

    for thresh in candidates:
        y_pred = [1 if p >= thresh else 0 for p in y_prob]
        metrics = compute_classification_metrics(y_true, y_pred, y_prob)
        tn, fp = metrics.confusion_matrix[0]
        fn, tp = metrics.confusion_matrix[1]
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        balanced_acc = 0.5 * (metrics.recall + specificity)
        sweep.append(
            {
                "threshold": thresh,
                "accuracy": metrics.accuracy,
                "balanced_accuracy": round(balanced_acc, 6),
                "precision": metrics.precision,
                "recall": metrics.recall,
                "f1": metrics.f1,
            }
        )
        if balanced_acc > best_score:
            best_score = balanced_acc
            best_thresh = thresh
            best_metrics = metrics

    assert best_metrics is not None
    return best_thresh, {"best_metrics": best_metrics.model_dump(), "sweep": sweep}


def run_evaluation(dataset_path: Path, max_samples: int, batch_size: int, seed: int) -> Dict[str, Any]:
    """Run stratified 80:20 validation threshold calibration and held-out test evaluation."""
    t_start = time.time()
    records = load_records(dataset_path, max_samples=max_samples, seed=seed)
    all_labels = [int(r["label"]) for r in records]

    val_records, test_records = train_test_split(
        records,
        test_size=0.2,
        random_state=seed,
        stratify=all_labels,
    )

    settings = Settings()
    detector = DeBERTaDetector(settings)
    similarity = SemanticSimilarityScorer(settings)

    def _score_split(split_rows: List[Dict[str, Any]]) -> Tuple[List[int], List[float], List[float]]:
        ys, hs, nlis = [], [], []
        for start in range(0, len(split_rows), batch_size):
            y_b, h_b, n_b = score_batch(
                split_rows[start : start + batch_size],
                detector,
                similarity,
                settings,
            )
            ys.extend(y_b)
            hs.extend(h_b)
            nlis.extend(n_b)
        return ys, hs, nlis

    y_val, h_val, nli_val = _score_split(val_records)
    selected_threshold, val_info = select_best_threshold(y_val, h_val)
    nli_val_thresh, nli_val_info = select_best_threshold(y_val, nli_val)

    y_test, h_test, nli_test = _score_split(test_records)
    y_test_pred = [1 if p >= selected_threshold else 0 for p in h_test]
    test_metrics = compute_classification_metrics(y_test, y_test_pred, h_test)

    y_test_nli_pred = [1 if p >= nli_val_thresh else 0 for p in nli_test]
    test_nli_metrics = compute_classification_metrics(y_test, y_test_nli_pred, nli_test)

    return {
        "dataset_path": str(dataset_path),
        "total_samples_evaluated": len(records),
        "validation_count": len(val_records),
        "test_count": len(test_records),
        "random_seed": seed,
        "weights_active": {"deberta": 0.5, "gemini": 0.0, "semantic": 0.5},
        "elapsed_seconds": round(time.time() - t_start, 2),
        "combined_pipeline": {
            "selected_threshold": selected_threshold,
            "validation_results": val_info["best_metrics"],
            "validation_threshold_sweep": val_info["sweep"],
            "test_results": test_metrics.model_dump(),
        },
        "deberta_nli_only_comparison": {
            "selected_threshold": nli_val_thresh,
            "validation_results": nli_val_info["best_metrics"],
            "test_results": test_nli_metrics.model_dump(),
        },
    }


def main() -> None:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    parser = argparse.ArgumentParser(description="Stratified 80:20 HaluEval evaluation.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=PROJECT_ROOT / "datasets" / "processed" / "halueval_qa.jsonl",
    )
    parser.add_argument("--max-samples", type=int, default=0, help="0 uses all rows.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    report = run_evaluation(
        dataset_path=args.dataset,
        max_samples=args.max_samples,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
