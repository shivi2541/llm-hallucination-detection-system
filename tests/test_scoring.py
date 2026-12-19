"""Unit tests for score fusion and Scikit-learn evaluation metrics."""

import pytest

from app.config import Settings
from app.schemas import (
    DetectorResult,
    JudgeResult,
    JudgeVerdict,
    SemanticSimilarityResult,
    VerdictLabel,
)
from app.scoring import (
    EvaluationError,
    classify_risk_score,
    combine_scores,
    compute_classification_metrics,
)


def _sample_detector(prob: float) -> DetectorResult:
    return DetectorResult(
        model_name="MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
        mode="nli",
        predicted_label="contradiction" if prob >= 0.5 else "entailment",
        probabilities={"entailment": round(1.0 - prob, 6), "neutral": 0.0, "contradiction": prob},
        hallucination_probability=prob,
        faithfulness_score=round(1.0 - prob, 6),
    )


def _sample_similarity(score: float) -> SemanticSimilarityResult:
    return SemanticSimilarityResult(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        raw_cosine_similarity=score,
        similarity_score=score,
    )


def test_combine_scores_equal_weights_with_all_three_components() -> None:
    settings = Settings(hallucination_threshold=0.6, uncertain_threshold=0.35)
    # Default weights are 1/3 each
    detector = _sample_detector(0.9)  # S_nli = 0.1
    judge = JudgeResult(
        status="completed",
        model_name="gemini-2.5-flash",
        verdict=JudgeVerdict.CONTRADICTED,
        hallucination_probability=0.6,  # S_judge = 0.4
        unsupported_claims=["Wrong year"],
        reasoning="Contradicts source.",
    )
    similarity = _sample_similarity(0.3)  # S_semantic = 0.3

    combined = combine_scores(detector, judge, settings, similarity=similarity)
    expected_h = (1 / 3) * (1 - 0.1) + (1 / 3) * (1 - 0.4) + (1 / 3) * (1 - 0.3)
    assert combined.risk_score == pytest.approx(expected_h, abs=1e-5)
    assert sum(combined.weights_used.values()) == pytest.approx(1.0, abs=1e-6)
    assert combined.component_scores == {"S_nli": 0.1, "S_judge": 0.4, "S_semantic": 0.3}
    assert combined.verdict == VerdictLabel.HALLUCINATED


def test_combine_scores_renormalizes_when_gemini_unavailable() -> None:
    settings = Settings(hallucination_threshold=0.6, uncertain_threshold=0.35)
    detector = _sample_detector(0.8)  # S_nli = 0.2
    judge = JudgeResult(status="unavailable", message="No key")
    similarity = _sample_similarity(0.6)  # S_semantic = 0.6

    combined = combine_scores(detector, judge, settings, similarity=similarity)
    assert combined.weights_used["gemini"] == 0.0
    assert combined.weights_used["deberta"] == pytest.approx(0.5, abs=1e-5)
    assert combined.weights_used["semantic"] == pytest.approx(0.5, abs=1e-5)
    assert sum(combined.weights_used.values()) == pytest.approx(1.0, abs=1e-6)
    # H = 0.5*(1 - 0.2) + 0.5*(1 - 0.6) = 0.4 + 0.2 = 0.6
    assert combined.risk_score == pytest.approx(0.6, abs=1e-5)
    assert combined.verdict == VerdictLabel.HALLUCINATED


def test_combine_scores_zero_weights_fall_back_to_equal_active_weights() -> None:
    settings = Settings(deberta_weight=0.0, gemini_weight=0.0, semantic_weight=0.0)
    detector = _sample_detector(0.2)
    judge = JudgeResult(status="skipped")
    similarity = _sample_similarity(0.8)

    combined = combine_scores(detector, judge, settings, similarity=similarity)
    assert sum(combined.weights_used.values()) == pytest.approx(1.0, abs=1e-6)
    assert combined.weights_used["deberta"] == pytest.approx(0.5)
    assert combined.weights_used["semantic"] == pytest.approx(0.5)
    assert combined.risk_score == pytest.approx(0.2)


def test_combine_scores_with_completed_judge_without_similarity() -> None:
    settings = Settings(
        deberta_weight=0.4,
        gemini_weight=0.6,
        semantic_weight=0.0,
        hallucination_threshold=0.6,
        uncertain_threshold=0.35,
    )
    detector = _sample_detector(0.8)
    judge = JudgeResult(
        status="completed",
        model_name="gemini-2.5-flash",
        verdict=JudgeVerdict.CONTRADICTED,
        hallucination_probability=0.9,
        unsupported_claims=["Wrong year"],
        reasoning="Contradicts source.",
    )
    combined = combine_scores(detector, judge, settings)
    assert combined.risk_score == pytest.approx(0.4 * 0.8 + 0.6 * 0.9, abs=1e-6)
    assert combined.verdict == VerdictLabel.HALLUCINATED
    assert combined.weights_used == {"deberta": 0.4, "gemini": 0.6, "semantic": 0.0}


def test_combine_scores_falls_back_to_deberta_when_judge_and_similarity_absent() -> None:
    settings = Settings(hallucination_threshold=0.6, uncertain_threshold=0.35)
    detector = _sample_detector(0.2)
    judge = JudgeResult(status="skipped", message="Disabled")
    combined = combine_scores(detector, judge, settings)
    assert combined.risk_score == pytest.approx(0.2)
    assert combined.verdict == VerdictLabel.FAITHFUL
    assert combined.weights_used == {"deberta": 1.0, "gemini": 0.0, "semantic": 0.0}


def test_classify_risk_score_boundaries() -> None:
    assert classify_risk_score(0.6, 0.6, 0.35) == VerdictLabel.HALLUCINATED
    assert classify_risk_score(0.35, 0.6, 0.35) == VerdictLabel.UNCERTAIN
    assert classify_risk_score(0.34, 0.6, 0.35) == VerdictLabel.FAITHFUL


def test_compute_classification_metrics_real_sklearn() -> None:
    y_true = [0, 0, 1, 1]
    y_pred = [0, 1, 1, 1]
    y_prob = [0.1, 0.65, 0.8, 0.95]

    metrics = compute_classification_metrics(y_true, y_pred, y_prob)
    assert metrics.accuracy == pytest.approx(0.75)
    assert metrics.precision == pytest.approx(2 / 3, abs=1e-5)
    assert metrics.recall == pytest.approx(1.0)
    assert metrics.f1 == pytest.approx(0.8)
    assert metrics.roc_auc == pytest.approx(1.0)
    assert metrics.confusion_matrix == [[1, 1], [0, 2]]
    assert metrics.support_faithful == 2
    assert metrics.support_hallucinated == 2
    assert metrics.notes is None


def test_compute_classification_metrics_single_class_auc_none() -> None:
    metrics = compute_classification_metrics([1, 1, 1], [1, 0, 1], [0.9, 0.4, 0.8])
    assert metrics.roc_auc is None
    assert metrics.notes is not None
    assert metrics.confusion_matrix == [[0, 0], [1, 2]]


def test_compute_classification_metrics_rejects_invalid_inputs() -> None:
    with pytest.raises(EvaluationError):
        compute_classification_metrics([], [], [])
    with pytest.raises(EvaluationError):
        compute_classification_metrics([0, 1], [0], [0.2, 0.8])
    with pytest.raises(EvaluationError):
        compute_classification_metrics([0, 2], [0, 1], [0.1, 0.9])
