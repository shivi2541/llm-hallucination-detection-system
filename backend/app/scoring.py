"""Risk score aggregation and real Scikit-learn classification metrics."""

from __future__ import annotations

from typing import Dict, Optional, Sequence

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from app.config import Settings
from app.schemas import (
    CombinedScoreResult,
    DetectorResult,
    EvaluationMetrics,
    JudgeResult,
    SemanticSimilarityResult,
    VerdictLabel,
)


class EvaluationError(ValueError):
    """Raised when evaluation inputs or labels are invalid."""


def classify_risk_score(
    risk_score: float,
    hallucination_threshold: float,
    uncertain_threshold: float,
) -> VerdictLabel:
    """Map a [0, 1] risk score into a discrete verdict label."""
    if risk_score >= hallucination_threshold:
        return VerdictLabel.HALLUCINATED
    if risk_score >= uncertain_threshold:
        return VerdictLabel.UNCERTAIN
    return VerdictLabel.FAITHFUL


def _normalize_active_weights(raw_weights: Dict[str, float]) -> Dict[str, float]:
    """Normalize active component weights so they always sum to exactly 1.0."""
    active_keys = [k for k, v in raw_weights.items() if v is not None]
    if not active_keys:
        return {}

    cleaned = {k: max(0.0, float(raw_weights[k])) for k in active_keys}
    total = sum(cleaned.values())
    if total <= 0.0:
        equal = 1.0 / len(active_keys)
        normalized = {k: equal for k in active_keys}
    else:
        normalized = {k: cleaned[k] / total for k in active_keys}

    rounded = {k: round(normalized[k], 6) for k in active_keys}
    largest_key = max(active_keys, key=lambda k: rounded[k])
    other_sum = sum(v for k, v in rounded.items() if k != largest_key)
    rounded[largest_key] = round(1.0 - other_sum, 6)
    return rounded


def combine_scores(
    detector: DetectorResult,
    judge: JudgeResult,
    settings: Settings,
    similarity: Optional[SemanticSimilarityResult] = None,
) -> CombinedScoreResult:
    """Compute weighted hallucination score H = w1(1 - S_nli) + w2(1 - S_judge) + w3(1 - S_semantic)."""
    s_nli = (
        detector.faithfulness_score
        if detector.faithfulness_score is not None
        else 1.0 - detector.hallucination_probability
    )
    s_nli = round(min(1.0, max(0.0, float(s_nli))), 6)

    component_scores: Dict[str, float] = {"S_nli": s_nli}
    active_raw_weights: Dict[str, float] = {"deberta": settings.deberta_weight}

    judge_active = (
        judge.status == "completed"
        and (judge.faithfulness_score is not None or judge.hallucination_probability is not None)
    )
    if judge_active:
        s_judge = (
            judge.faithfulness_score
            if judge.faithfulness_score is not None
            else 1.0 - float(judge.hallucination_probability)
        )
        s_judge = round(min(1.0, max(0.0, float(s_judge))), 6)
        component_scores["S_judge"] = s_judge
        active_raw_weights["gemini"] = settings.gemini_weight

    if similarity is not None:
        s_semantic = round(min(1.0, max(0.0, float(similarity.similarity_score))), 6)
        component_scores["S_semantic"] = s_semantic
        active_raw_weights["semantic"] = settings.semantic_weight

    normalized_active = _normalize_active_weights(active_raw_weights)

    w_deberta = normalized_active.get("deberta", 0.0)
    w_gemini = normalized_active.get("gemini", 0.0)
    w_semantic = normalized_active.get("semantic", 0.0)

    weights_used = {
        "deberta": w_deberta,
        "gemini": w_gemini,
        "semantic": w_semantic,
    }

    h_score = (
        w_deberta * (1.0 - s_nli)
        + w_gemini * (1.0 - component_scores.get("S_judge", 1.0))
        + w_semantic * (1.0 - component_scores.get("S_semantic", 1.0))
    )
    risk_score = round(min(1.0, max(0.0, float(h_score))), 6)

    verdict = classify_risk_score(
        risk_score=risk_score,
        hallucination_threshold=settings.hallucination_threshold,
        uncertain_threshold=settings.uncertain_threshold,
    )

    parts = [f"NLI faithfulness S_nli={s_nli:.2%} (w1={w_deberta:.3f})"]
    if judge_active:
        parts.append(f"Gemini S_judge={component_scores['S_judge']:.2%} (w2={w_gemini:.3f})")
    else:
        parts.append(f"Gemini {judge.status} (w2=0.000)")
    if similarity is not None:
        parts.append(f"Semantic S_semantic={component_scores['S_semantic']:.2%} (w3={w_semantic:.3f})")

    explanation = "H = w1(1-S_nli) + w2(1-S_judge) + w3(1-S_semantic): " + "; ".join(parts) + "."

    return CombinedScoreResult(
        risk_score=risk_score,
        verdict=verdict,
        weights_used=weights_used,
        component_scores=component_scores,
        explanation=explanation,
    )


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    y_prob: Sequence[float],
) -> EvaluationMetrics:
    """Compute genuine binary classification metrics using Scikit-learn."""
    if not y_true:
        raise EvaluationError("Cannot compute evaluation metrics on an empty sample list.")
    if not (len(y_true) == len(y_pred) == len(y_prob)):
        raise EvaluationError("y_true, y_pred, and y_prob must have identical lengths.")

    unique_true = set(y_true)
    if not unique_true.issubset({0, 1}):
        raise EvaluationError(f"Ground truth labels must be binary (0 or 1); got {unique_true}.")

    accuracy = float(accuracy_score(y_true, y_pred))
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()

    support_faithful = sum(1 for label in y_true if label == 0)
    support_hallucinated = sum(1 for label in y_true if label == 1)

    roc_auc: float | None = None
    notes: str | None = None
    if len(unique_true) == 2:
        roc_auc = round(float(roc_auc_score(y_true, y_prob)), 6)
    else:
        notes = (
            "ROC-AUC is undefined because the evaluated subset contains only one ground-truth class."
        )

    return EvaluationMetrics(
        accuracy=round(accuracy, 6),
        precision=round(precision, 6),
        recall=round(recall, 6),
        f1=round(f1, 6),
        roc_auc=roc_auc,
        confusion_matrix=cm,
        support_faithful=support_faithful,
        support_hallucinated=support_hallucinated,
        notes=notes,
    )
