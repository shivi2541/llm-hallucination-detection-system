"""Unit tests for DeBERTa detector utilities and Gemini Judge error handling."""

from types import SimpleNamespace
import pytest

from app.config import Settings
from app.detector import (
    DeBERTaDetector,
    DetectorNotReadyError,
    compute_hallucination_probability,
    infer_head_mode,
)
from app.judge import GeminiJudge, JudgeServiceError, JudgeUnavailableError


def test_infer_head_mode_nli_and_binary() -> None:
    mode, labels = infer_head_mode({0: "ENTAILMENT", 1: "NEUTRAL", 2: "CONTRADICTION"})
    assert mode == "nli"
    assert labels == {0: "entailment", 1: "neutral", 2: "contradiction"}

    bin_mode, bin_labels = infer_head_mode({0: "faithful", 1: "hallucinated"})
    assert bin_mode == "binary"
    assert bin_labels == {0: "faithful", 1: "hallucinated"}


def test_infer_head_mode_rejects_unsupported_heads() -> None:
    with pytest.raises(DetectorNotReadyError):
        infer_head_mode({0: "pos", 1: "neg", 2: "other"})


def test_compute_hallucination_probability_mappings() -> None:
    assert compute_hallucination_probability(
        "nli", {"entailment": 0.9, "neutral": 0.1, "contradiction": 0.0}
    ) == pytest.approx(0.05)
    assert compute_hallucination_probability(
        "nli", {"entailment": 0.0, "neutral": 0.2, "contradiction": 0.8}
    ) == pytest.approx(0.9)
    assert compute_hallucination_probability(
        "binary", {"faithful": 0.25, "hallucinated": 0.75}
    ) == pytest.approx(0.75)


def test_missing_checkpoint_path_raises_detector_not_ready(tmp_path) -> None:
    missing = tmp_path / "does_not_exist"
    settings = Settings(checkpoint_path=str(missing))
    with pytest.raises(DetectorNotReadyError):
        DeBERTaDetector(settings)


def test_gemini_judge_raises_unavailable_without_api_key() -> None:
    settings = Settings(gemini_api_key=None)
    judge = GeminiJudge(settings)
    with pytest.raises(JudgeUnavailableError):
        judge.evaluate(context="Sky is blue.", response="Sky is blue.")


def test_gemini_judge_handles_malformed_json(monkeypatch) -> None:
    settings = Settings(gemini_api_key="test-key-value")
    judge = GeminiJudge(settings)

    class FakeModels:
        @staticmethod
        def generate_content(**kwargs):
            return SimpleNamespace(text="{not-valid-json")

    fake_client = SimpleNamespace(models=FakeModels())
    monkeypatch.setattr(judge, "_get_client", lambda: fake_client)

    with pytest.raises(JudgeServiceError):
        judge.evaluate(context="Context", response="Response")


def test_resolved_checkpoint_path_handles_relative_paths() -> None:
    from app.config import BACKEND_ROOT

    settings = Settings(checkpoint_path="../checkpoints/deberta-halueval")
    assert settings.resolved_checkpoint_path == (BACKEND_ROOT.parent / "checkpoints" / "deberta-halueval").resolve()


def test_gemini_judge_client_configures_http_timeout(monkeypatch) -> None:
    captured = {}

    class FakeClient:
        def __init__(self, api_key=None, http_options=None):
            captured["api_key"] = api_key
            captured["http_options"] = http_options

    monkeypatch.setattr("app.judge.genai.Client", FakeClient)
    settings = Settings(gemini_api_key="test-key", gemini_timeout_seconds=12.5)
    judge = GeminiJudge(settings)
    judge._get_client()

    assert captured["api_key"] == "test-key"
    assert captured["http_options"].timeout == 12500
    assert captured["http_options"].retry_options.attempts == 2


def test_deberta_predict_batch_matches_single_predict() -> None:
    import torch

    detector = DeBERTaDetector(Settings())
    detector._mode = "nli"
    detector._id2label = {0: "entailment", 1: "neutral", 2: "contradiction"}
    detector._device = torch.device("cpu")

    class FakeTokenizer:
        def __call__(self, premises, hyps=None, padding=False, truncation=True, max_length=512, return_tensors="pt"):
            items = premises if isinstance(premises, list) else [premises]
            hyps_list = hyps if isinstance(hyps, list) else [hyps]
            # Encode a simple length flag so outputs depend deterministically on hypothesis text
            ids = [[1.0 if "false" in h else 0.0] for h in hyps_list]
            return {"input_ids": torch.tensor(ids, dtype=torch.float32)}

    class FakeModel:
        def __call__(self, input_ids):
            rows = []
            for row in input_ids.tolist():
                if row[0] > 0.5:
                    rows.append([0.0, 0.0, 4.0])  # contradiction
                else:
                    rows.append([4.0, 0.0, 0.0])  # entailment
            return SimpleNamespace(logits=torch.tensor(rows, dtype=torch.float32))

    detector._tokenizer = FakeTokenizer()
    detector._model = FakeModel()

    samples = [
        {"prompt": "Q1", "context": "Sky is blue.", "response": "Sky is blue."},
        {"prompt": "Q2", "context": "Sky is blue.", "response": "This is false."},
    ]
    batched = detector.predict_batch(samples, batch_size=2)
    single_0 = detector.predict(context="Sky is blue.", response="Sky is blue.", prompt="Q1")
    single_1 = detector.predict(context="Sky is blue.", response="This is false.", prompt="Q2")

    assert batched[0].predicted_label == "entailment"
    assert batched[1].predicted_label == "contradiction"
    assert batched[0].hallucination_probability == pytest.approx(single_0.hallucination_probability)
    assert batched[1].hallucination_probability == pytest.approx(single_1.hallucination_probability)
