"""Google Gemini API LLM-as-a-Judge verifier."""

from __future__ import annotations

import json
import logging
import threading
from typing import List, Literal, Optional

from google import genai
from google.genai import types
from pydantic import BaseModel, Field, ValidationError

from app.config import Settings
from app.schemas import JudgeResult, JudgeVerdict

logger = logging.getLogger(__name__)


class JudgeServiceError(RuntimeError):
    """Raised when the Gemini API judge fails during evaluation."""


class JudgeUnavailableError(JudgeServiceError):
    """Raised when Gemini API credentials are missing."""


class _GeminiJudgePayload(BaseModel):
    """Internal strict JSON schema requested from Gemini."""

    verdict: Literal["supported", "contradicted", "unverifiable"]
    hallucination_probability: float = Field(ge=0.0, le=1.0)
    unsupported_claims: List[str] = Field(default_factory=list)
    reasoning: str = Field(min_length=1)


_SYSTEM_INSTRUCTION = (
    "You are a strict factual consistency evaluator for LLM outputs. "
    "Compare the candidate LLM response strictly against the provided reference context. "
    "Do not rely on outside knowledge unless the context clearly supports it. "
    "Classify the response as:\n"
    "- 'supported': every factual claim in the response is grounded in the reference context.\n"
    "- 'contradicted': one or more claims conflict with the reference context.\n"
    "- 'unverifiable': the response introduces claims not supported by the reference context.\n"
    "Provide a calibrated hallucination_probability in [0.0, 1.0], list any unsupported or "
    "contradicted claims concisely, and give a short factual reasoning."
)


class GeminiJudge:
    """Wrapper around Google Gemini API for structured hallucination judging."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client: Optional[genai.Client] = None
        self._client_lock = threading.Lock()

    def _get_client(self) -> genai.Client:
        if not self._settings.is_gemini_configured:
            raise JudgeUnavailableError(
                "GEMINI_API_KEY is not configured in environment variables."
            )
        if self._client is None:
            with self._client_lock:
                if self._client is None:
                    timeout_ms = int(self._settings.gemini_timeout_seconds * 1000)
                    retry_options = types.HttpRetryOptions(
                        attempts=2,
                        initial_delay=1.0,
                        max_delay=3.0,
                    )
                    self._client = genai.Client(
                        api_key=self._settings.gemini_api_key,
                        http_options=types.HttpOptions(
                            timeout=timeout_ms,
                            retry_options=retry_options,
                        ),
                    )
        return self._client

    def evaluate(self, context: str, response: str, prompt: str = "") -> JudgeResult:
        """Evaluate response faithfulness using the Gemini API."""
        client = self._get_client()

        user_content = (
            f"User Prompt: {prompt or '(not provided)'}\n\n"
            f"Reference Context:\n{context}\n\n"
            f"Candidate LLM Response:\n{response}"
        )

        try:
            api_response = client.models.generate_content(
                model=self._settings.gemini_model,
                contents=user_content,
                config=types.GenerateContentConfig(
                    system_instruction=_SYSTEM_INSTRUCTION,
                    temperature=0.0,
                    response_mime_type="application/json",
                    response_schema=_GeminiJudgePayload,
                ),
            )
        except Exception as exc:
            logger.exception("Gemini API request failed")
            raise JudgeServiceError(f"Gemini API request failed: {exc}") from exc

        raw_text = getattr(api_response, "text", None)
        if not raw_text:
            raise JudgeServiceError("Gemini API returned an empty response body.")

        try:
            parsed_json = json.loads(raw_text)
            payload = _GeminiJudgePayload.model_validate(parsed_json)
        except (json.JSONDecodeError, ValidationError) as exc:
            raise JudgeServiceError(
                f"Gemini API returned malformed structured JSON: {exc}"
            ) from exc

        hall_prob = round(
            min(1.0, max(0.0, float(payload.hallucination_probability))), 6
        )
        return JudgeResult(
            status="completed",
            model_name=self._settings.gemini_model,
            verdict=JudgeVerdict(payload.verdict),
            hallucination_probability=hall_prob,
            faithfulness_score=round(max(0.0, min(1.0, 1.0 - hall_prob)), 6),
            unsupported_claims=[claim.strip() for claim in payload.unsupported_claims if claim.strip()],
            reasoning=payload.reasoning.strip(),
        )
