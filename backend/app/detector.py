"""Hugging Face DeBERTa-v3-base hallucination detector."""

from __future__ import annotations

import logging
import threading
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from app.config import Settings
from app.schemas import DetectorResult

logger = logging.getLogger(__name__)


class DetectorNotReadyError(RuntimeError):
    """Raised when the DeBERTa model cannot be loaded or run."""


def resolve_device(requested_device: str) -> torch.device:
    """Resolve PyTorch compute device cleanly."""
    normalized = (requested_device or "auto").strip().lower()
    if normalized == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(normalized)


def infer_head_mode(id2label: Dict[int, str]) -> Tuple[Literal["nli", "binary"], Dict[int, str]]:
    """Inspect model id2label mapping and determine NLI vs binary classification mode."""
    normalized = {int(idx): str(label).strip().lower() for idx, label in id2label.items()}
    label_values = set(normalized.values())

    if "entailment" in label_values and "contradiction" in label_values:
        return "nli", normalized
    if len(normalized) == 2:
        return "binary", normalized
    raise DetectorNotReadyError(
        f"Unsupported classification head labels for hallucination detection: {normalized}"
    )


def compute_hallucination_probability(
    mode: Literal["nli", "binary"],
    probabilities: Dict[str, float],
) -> float:
    """Map real class softmax probabilities to a [0, 1] hallucination probability.

    - In NLI mode: contradiction is weighted 1.0, neutral (unsupported/unverified) is
      weighted 0.5, and entailment is weighted 0.0.
    - In binary mode: uses the probability of the positive hallucinated class.
    """
    if mode == "nli":
        contradiction = probabilities.get("contradiction", 0.0)
        neutral = probabilities.get("neutral", 0.0)
        score = contradiction + 0.5 * neutral
        return round(min(1.0, max(0.0, float(score))), 6)

    for key in ("hallucinated", "hallucination", "1", "label_1"):
        if key in probabilities:
            return round(min(1.0, max(0.0, float(probabilities[key]))), 6)

    # Fallback for generic 2-class mapping where second label is positive class
    ordered_keys = list(probabilities.keys())
    if len(ordered_keys) == 2:
        return round(min(1.0, max(0.0, float(probabilities[ordered_keys[1]]))), 6)

    raise DetectorNotReadyError(f"Could not determine positive hallucination class from {probabilities}")


class DeBERTaDetector:
    """Thread-safe wrapper around Hugging Face DeBERTa-v3-base sequence classification."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._lock = threading.Lock()
        self._tokenizer = None
        self._model = None
        self._device: Optional[torch.device] = None
        self._mode: Optional[Literal["nli", "binary"]] = None
        self._id2label: Dict[int, str] = {}
        self._loaded_identifier: str = self._resolve_model_source()

    def _resolve_model_source(self) -> str:
        checkpoint = self._settings.resolved_checkpoint_path
        if checkpoint is not None:
            if not checkpoint.exists():
                raise DetectorNotReadyError(
                    f"Configured CHECKPOINT_PATH does not exist: {checkpoint}"
                )
            return str(checkpoint)
        return self._settings.deberta_model_name

    @property
    def is_loaded(self) -> bool:
        """Return True when tokenizer and model weights are loaded in memory."""
        return self._model is not None and self._tokenizer is not None

    @property
    def model_identifier(self) -> str:
        """Return the configured Hugging Face model ID or local checkpoint path."""
        return self._loaded_identifier

    def load(self) -> None:
        """Load DeBERTa tokenizer and model weights lazily and idempotently."""
        if self.is_loaded:
            return

        with self._lock:
            if self.is_loaded:
                return

            source = self._resolve_model_source()
            self._loaded_identifier = source
            device = resolve_device(self._settings.device)
            token = self._settings.hf_token

            logger.info("Loading DeBERTa model '%s' on device '%s'", source, device)
            try:
                tokenizer = AutoTokenizer.from_pretrained(source, token=token)
                model = AutoModelForSequenceClassification.from_pretrained(source, token=token)
                model.to(device)
                model.eval()
            except Exception as exc:
                raise DetectorNotReadyError(
                    f"Failed to load DeBERTa model '{source}': {exc}"
                ) from exc

            raw_id2label = getattr(model.config, "id2label", None) or {}
            mode, normalized_labels = infer_head_mode(raw_id2label)

            self._tokenizer = tokenizer
            self._model = model
            self._device = device
            self._mode = mode
            self._id2label = normalized_labels
            logger.info("Loaded DeBERTa model '%s' in '%s' mode", source, mode)

    def _build_result(self, probs_row: Sequence[float]) -> DetectorResult:
        assert self._mode is not None
        probabilities: Dict[str, float] = {}
        for idx, prob in enumerate(probs_row):
            label_name = self._id2label.get(idx, f"label_{idx}")
            probabilities[label_name] = round(float(prob), 6)

        predicted_label = max(probabilities, key=probabilities.get)
        hallucination_prob = compute_hallucination_probability(self._mode, probabilities)

        return DetectorResult(
            model_name=self._loaded_identifier,
            mode=self._mode,
            predicted_label=predicted_label,
            probabilities=probabilities,
            hallucination_probability=hallucination_prob,
            faithfulness_score=round(max(0.0, min(1.0, 1.0 - hallucination_prob)), 6),
        )

    def predict(self, context: str, response: str, prompt: str = "") -> DetectorResult:
        """Run real DeBERTa forward pass to score response faithfulness against context."""
        if not self.is_loaded:
            self.load()

        assert self._tokenizer is not None
        assert self._model is not None
        assert self._device is not None

        premise = f"Question: {prompt}\nContext: {context}" if prompt else context
        hypothesis = response

        try:
            encoded = self._tokenizer(
                premise,
                hypothesis,
                truncation=True,
                max_length=self._settings.max_seq_length,
                return_tensors="pt",
            )
            encoded = {key: tensor.to(self._device) for key, tensor in encoded.items()}

            with torch.inference_mode():
                outputs = self._model(**encoded)
                logits = outputs.logits.squeeze(0)
                probs_tensor = torch.softmax(logits, dim=-1)
                probs_list = probs_tensor.detach().cpu().tolist()
        except Exception as exc:
            raise DetectorNotReadyError(f"DeBERTa inference failed: {exc}") from exc

        return self._build_result(probs_list)

    def predict_batch(
        self,
        samples: Sequence[Dict[str, str]],
        batch_size: Optional[int] = None,
    ) -> List[DetectorResult]:
        """Run length-bucketed batched DeBERTa inference, preserving input order."""
        if not samples:
            return []

        # Preserve compatibility when tests monkeypatch detector.predict on an instance
        if "predict" in self.__dict__:
            return [
                self.predict(
                    context=item["context"],
                    response=item["response"],
                    prompt=item.get("prompt", ""),
                )
                for item in samples
            ]

        if not self.is_loaded:
            self.load()

        assert self._tokenizer is not None
        assert self._model is not None
        assert self._device is not None

        # On CPU, small length-sorted micro-batches avoid quadratic padding overhead in DeBERTa.
        default_step = 4 if self._device.type == "cpu" else 16
        step = max(1, int(batch_size)) if batch_size is not None else default_step

        indexed_samples = sorted(
            enumerate(samples),
            key=lambda pair: (
                len(pair[1].get("prompt", ""))
                + len(pair[1]["context"])
                + len(pair[1]["response"])
            ),
        )

        ordered_results: List[Optional[DetectorResult]] = [None] * len(samples)
        for start in range(0, len(indexed_samples), step):
            chunk_pairs = indexed_samples[start : start + step]
            premises = [
                f"Question: {item['prompt']}\nContext: {item['context']}"
                if item.get("prompt")
                else item["context"]
                for _, item in chunk_pairs
            ]
            hypotheses = [item["response"] for _, item in chunk_pairs]

            try:
                encoded = self._tokenizer(
                    premises,
                    hypotheses,
                    padding=True,
                    truncation=True,
                    max_length=self._settings.max_seq_length,
                    return_tensors="pt",
                )
                encoded = {key: tensor.to(self._device) for key, tensor in encoded.items()}

                with torch.inference_mode():
                    outputs = self._model(**encoded)
                    probs_tensor = torch.softmax(outputs.logits, dim=-1)
                    probs_rows = probs_tensor.detach().cpu().tolist()
            except Exception as exc:
                raise DetectorNotReadyError(f"DeBERTa batched inference failed: {exc}") from exc

            for (orig_idx, _), probs_row in zip(chunk_pairs, probs_rows):
                ordered_results[orig_idx] = self._build_result(probs_row)

        return [res for res in ordered_results if res is not None]
