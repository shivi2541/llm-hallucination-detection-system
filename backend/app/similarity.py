"""Semantic similarity scoring using a Hugging Face sentence-transformer via Transformers + PyTorch."""

from __future__ import annotations

import logging
import threading
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from app.config import Settings
from app.detector import resolve_device
from app.schemas import SemanticSimilarityResult

logger = logging.getLogger(__name__)


class SemanticSimilarityError(RuntimeError):
    """Raised when semantic similarity model loading or inference fails."""


def mean_pool_and_normalize(
    last_hidden_state: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Apply attention-mask-aware mean pooling and L2 normalization."""
    mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    sum_embeddings = torch.sum(last_hidden_state * mask_expanded, dim=1)
    token_counts = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
    pooled = sum_embeddings / token_counts
    return F.normalize(pooled, p=2, dim=1)


def compute_cosine_similarity(
    embedding_a: torch.Tensor,
    embedding_b: torch.Tensor,
) -> float:
    """Compute cosine similarity between two L2-normalized 1D/2D tensors."""
    vec_a = embedding_a.squeeze(0)
    vec_b = embedding_b.squeeze(0)
    return float(torch.dot(vec_a, vec_b).item())


class SemanticSimilarityScorer:
    """Lazy, thread-safe sentence-transformer embedding similarity scorer."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._lock = threading.Lock()
        self._tokenizer = None
        self._model = None
        self._device: Optional[torch.device] = None

    @property
    def is_loaded(self) -> bool:
        """Return True when tokenizer and embedding model weights are loaded."""
        return self._model is not None and self._tokenizer is not None

    @property
    def model_identifier(self) -> str:
        """Return the configured embedding model name."""
        return self._settings.similarity_model_name

    def load(self) -> None:
        """Load tokenizer and embedding model lazily and idempotently."""
        if self.is_loaded:
            return

        with self._lock:
            if self.is_loaded:
                return

            model_name = self._settings.similarity_model_name
            device = resolve_device(self._settings.device)
            token = self._settings.hf_token

            logger.info("Loading semantic similarity model '%s' on device '%s'", model_name, device)
            try:
                tokenizer = AutoTokenizer.from_pretrained(model_name, token=token)
                model = AutoModel.from_pretrained(model_name, token=token)
                model.to(device)
                model.eval()
            except Exception as exc:
                raise SemanticSimilarityError(
                    f"Failed to load semantic similarity model '{model_name}': {exc}"
                ) from exc

            self._tokenizer = tokenizer
            self._model = model
            self._device = device
            logger.info("Loaded semantic similarity model '%s'", model_name)

    def _encode(self, texts: list[str]) -> torch.Tensor:
        """Encode a list of texts into L2-normalized embeddings."""
        if not self.is_loaded:
            self.load()

        assert self._tokenizer is not None
        assert self._model is not None
        assert self._device is not None

        try:
            encoded = self._tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=self._settings.max_seq_length,
                return_tensors="pt",
            )
            encoded = {key: tensor.to(self._device) for key, tensor in encoded.items()}

            with torch.inference_mode():
                outputs = self._model(**encoded)
                return mean_pool_and_normalize(
                    outputs.last_hidden_state,
                    encoded["attention_mask"],
                )
        except Exception as exc:
            raise SemanticSimilarityError(f"Semantic similarity inference failed: {exc}") from exc

    def _build_result(self, raw_cosine: float) -> SemanticSimilarityResult:
        clamped_raw = round(max(-1.0, min(1.0, float(raw_cosine))), 6)
        normalized_score = round(max(0.0, min(1.0, clamped_raw)), 6)
        return SemanticSimilarityResult(
            model_name=self.model_identifier,
            raw_cosine_similarity=clamped_raw,
            similarity_score=normalized_score,
        )

    def score(self, context: str, response: str) -> SemanticSimilarityResult:
        """Compare candidate response against reference context via cosine similarity."""
        clean_context = (context or "").strip()
        clean_response = (response or "").strip()
        if not clean_context or not clean_response:
            raise SemanticSimilarityError(
                "Both context and response must be non-empty for semantic similarity."
            )

        embeddings = self._encode([clean_context, clean_response])
        raw_cosine = compute_cosine_similarity(embeddings[0], embeddings[1])
        return self._build_result(raw_cosine)

    def score_batch(
        self,
        pairs: Sequence[Tuple[str, str]],
        batch_size: int = 32,
    ) -> List[SemanticSimilarityResult]:
        """Compute cosine similarity for a sequence of (context, response) pairs in batches."""
        if not pairs:
            return []

        # Preserve compatibility when tests monkeypatch similarity.score on an instance
        if "score" in self.__dict__:
            return [self.score(context=ctx, response=rsp) for ctx, rsp in pairs]

        cleaned_pairs: List[Tuple[str, str]] = []
        unique_texts: List[str] = []
        text_to_index: Dict[str, int] = {}

        for ctx, rsp in pairs:
            clean_ctx = (ctx or "").strip()
            clean_rsp = (rsp or "").strip()
            if not clean_ctx or not clean_rsp:
                raise SemanticSimilarityError(
                    "Both context and response must be non-empty for semantic similarity."
                )
            cleaned_pairs.append((clean_ctx, clean_rsp))
            for text in (clean_ctx, clean_rsp):
                if text not in text_to_index:
                    text_to_index[text] = len(unique_texts)
                    unique_texts.append(text)

        step = max(1, int(batch_size))
        embedded_chunks: List[torch.Tensor] = []
        for start in range(0, len(unique_texts), step):
            chunk = unique_texts[start : start + step]
            embedded_chunks.append(self._encode(chunk).detach().cpu())

        all_embeddings = torch.cat(embedded_chunks, dim=0)
        results: List[SemanticSimilarityResult] = []
        for clean_ctx, clean_rsp in cleaned_pairs:
            emb_ctx = all_embeddings[text_to_index[clean_ctx]]
            emb_rsp = all_embeddings[text_to_index[clean_rsp]]
            raw_cosine = compute_cosine_similarity(emb_ctx, emb_rsp)
            results.append(self._build_result(raw_cosine))

        return results
