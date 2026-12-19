"""Unit tests for the Transformers + PyTorch SemanticSimilarityScorer."""

from types import SimpleNamespace
import pytest
import torch

from app.config import Settings
from app.similarity import (
    SemanticSimilarityError,
    SemanticSimilarityScorer,
    compute_cosine_similarity,
    mean_pool_and_normalize,
)


def test_mean_pool_and_normalize_respects_attention_mask() -> None:
    hidden = torch.tensor(
        [
            [[1.0, 0.0], [3.0, 0.0], [100.0, 100.0]],
        ]
    )
    mask = torch.tensor([[1, 1, 0]])
    pooled = mean_pool_and_normalize(hidden, mask)

    assert pooled.shape == (1, 2)
    # Masked padding token [100, 100] must be ignored -> mean([1,0], [3,0]) = [2,0] -> L2 [1,0]
    assert pooled[0, 0].item() == pytest.approx(1.0, abs=1e-6)
    assert pooled[0, 1].item() == pytest.approx(0.0, abs=1e-6)


def test_compute_cosine_similarity_extremes() -> None:
    a = torch.tensor([1.0, 0.0])
    b = torch.tensor([1.0, 0.0])
    c = torch.tensor([0.0, 1.0])
    d = torch.tensor([-1.0, 0.0])

    assert compute_cosine_similarity(a, b) == pytest.approx(1.0)
    assert compute_cosine_similarity(a, c) == pytest.approx(0.0)
    assert compute_cosine_similarity(a, d) == pytest.approx(-1.0)


def test_similarity_scorer_lazy_loading_and_empty_inputs() -> None:
    scorer = SemanticSimilarityScorer(Settings())
    assert scorer.is_loaded is False

    with pytest.raises(SemanticSimilarityError):
        scorer.score(context="   ", response="Valid response")
    with pytest.raises(SemanticSimilarityError):
        scorer.score(context="Valid context", response="\n\t")
    assert scorer.is_loaded is False


def test_similarity_scorer_raises_on_model_load_failure(monkeypatch) -> None:
    scorer = SemanticSimilarityScorer(Settings())

    def _fail_load(*args, **kwargs):
        raise OSError("Model download failed")

    monkeypatch.setattr("app.similarity.AutoTokenizer.from_pretrained", _fail_load)
    with pytest.raises(SemanticSimilarityError):
        scorer.load()


def test_similarity_scorer_end_to_end_tensor_pipeline(monkeypatch) -> None:
    scorer = SemanticSimilarityScorer(Settings())

    class FakeTokenizer:
        def __call__(self, texts, padding=True, truncation=True, max_length=512, return_tensors="pt"):
            # Map first text to [1, 0] signal and second text depending on content
            rows = []
            for text in texts:
                if "identical" in text:
                    rows.append([1.0, 0.0])
                else:
                    rows.append([0.0, 1.0])
            return {
                "input_ids": torch.tensor(rows, dtype=torch.float32),
                "attention_mask": torch.ones((len(texts), 1), dtype=torch.long),
            }

    class FakeModel(torch.nn.Module):
        def forward(self, input_ids, attention_mask=None):
            # Expand (B, 2) -> (B, 1, 2) as token embeddings
            return SimpleNamespace(last_hidden_state=input_ids.unsqueeze(1))

    scorer._tokenizer = FakeTokenizer()
    scorer._model = FakeModel()
    scorer._device = torch.device("cpu")

    same = scorer.score("identical context", "identical response")
    assert same.raw_cosine_similarity == pytest.approx(1.0)
    assert same.similarity_score == pytest.approx(1.0)

    orthogonal = scorer.score("identical context", "unrelated answer")
    assert orthogonal.raw_cosine_similarity == pytest.approx(0.0)
    assert orthogonal.similarity_score == pytest.approx(0.0)

    batched = scorer.score_batch(
        [
            ("identical context", "identical response"),
            ("identical context", "unrelated answer"),
        ],
        batch_size=4,
    )
    assert len(batched) == 2
    assert batched[0].similarity_score == pytest.approx(1.0)
    assert batched[1].similarity_score == pytest.approx(0.0)
