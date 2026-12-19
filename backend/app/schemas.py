"""Pydantic v2 schemas for request validation and structured API responses."""

from enum import Enum
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator


class VerdictLabel(str, Enum):
    """Final hallucination verdict categories."""

    FAITHFUL = "faithful"
    UNCERTAIN = "uncertain"
    HALLUCINATED = "hallucinated"


class JudgeVerdict(str, Enum):
    """Gemini LLM-as-a-judge groundedness categories."""

    SUPPORTED = "supported"
    CONTRADICTED = "contradicted"
    UNVERIFIABLE = "unverifiable"


class DetectRequest(BaseModel):
    """Input payload for single-response hallucination detection."""

    prompt: str = Field(
        default="",
        max_length=4000,
        description="Optional user question or instruction given to the LLM.",
    )
    context: str = Field(
        ...,
        min_length=1,
        max_length=12000,
        description="Reference context, source passage, or ground-truth knowledge.",
    )
    response: str = Field(
        ...,
        min_length=1,
        max_length=12000,
        description="Candidate LLM output to evaluate for hallucinations.",
    )
    use_judge: bool = Field(
        default=True,
        description="Whether to run Gemini API judge verification alongside DeBERTa-v3-base.",
    )

    @field_validator("context", "response")
    @classmethod
    def _strip_and_require_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be empty or whitespace-only.")
        return cleaned

    @field_validator("prompt")
    @classmethod
    def _strip_prompt(cls, value: str) -> str:
        return value.strip()


class DetectorResult(BaseModel):
    """Output produced by the Hugging Face DeBERTa-v3-base model."""

    model_name: str
    mode: Literal["nli", "binary"]
    predicted_label: str
    probabilities: Dict[str, float]
    hallucination_probability: float = Field(ge=0.0, le=1.0)
    faithfulness_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class JudgeResult(BaseModel):
    """Structured faithfulness evaluation from the Gemini API judge."""

    status: Literal["completed", "skipped", "unavailable"]
    model_name: Optional[str] = None
    verdict: Optional[JudgeVerdict] = None
    hallucination_probability: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    faithfulness_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    unsupported_claims: List[str] = Field(default_factory=list)
    reasoning: Optional[str] = None
    message: Optional[str] = None


class SemanticSimilarityResult(BaseModel):
    """Semantic similarity score between reference context and candidate response."""

    model_name: str
    raw_cosine_similarity: float = Field(ge=-1.0, le=1.0)
    similarity_score: float = Field(ge=0.0, le=1.0)


class CombinedScoreResult(BaseModel):
    """Aggregated hallucination risk score and final decision."""

    risk_score: float = Field(ge=0.0, le=1.0)
    verdict: VerdictLabel
    weights_used: Dict[str, float]
    component_scores: Dict[str, float] = Field(default_factory=dict)
    explanation: str


class DetectResponse(BaseModel):
    """Complete hallucination detection response."""

    detector: DetectorResult
    judge: JudgeResult
    similarity: Optional[SemanticSimilarityResult] = None
    combined: CombinedScoreResult


class EvaluateRequest(BaseModel):
    """Request payload for running real Scikit-learn evaluation on HaluEval files."""

    dataset_file: str = Field(
        ...,
        min_length=1,
        description="Relative path to a JSON or JSONL HaluEval dataset file inside datasets/.",
    )
    sample_limit: int = Field(
        default=50,
        ge=2,
        le=2000,
        description="Maximum number of real dataset samples to evaluate.",
    )
    use_judge: bool = Field(
        default=False,
        description="Include Gemini judge during batch evaluation (slower, requires GEMINI_API_KEY).",
    )
    use_similarity: bool = Field(
        default=True,
        description="Include sentence-transformer semantic similarity during batch evaluation.",
    )
    threshold: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional classification threshold override for binary hallucination prediction.",
    )


class EvaluationMetrics(BaseModel):
    """Real Scikit-learn binary classification metrics."""

    accuracy: float = Field(ge=0.0, le=1.0)
    precision: float = Field(ge=0.0, le=1.0)
    recall: float = Field(ge=0.0, le=1.0)
    f1: float = Field(ge=0.0, le=1.0)
    roc_auc: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    confusion_matrix: List[List[int]]
    support_faithful: int = Field(ge=0)
    support_hallucinated: int = Field(ge=0)
    notes: Optional[str] = None


class EvaluatedSamplePreview(BaseModel):
    """Per-sample evaluation outcome for inspection."""

    index: int
    prompt: str
    ground_truth_hallucinated: int = Field(ge=0, le=1)
    predicted_hallucinated: int = Field(ge=0, le=1)
    risk_score: float = Field(ge=0.0, le=1.0)
    verdict: VerdictLabel


class EvaluateResponse(BaseModel):
    """Response from HaluEval benchmark evaluation."""

    dataset_file: str
    evaluated_count: int
    threshold_used: float
    detector_model: str
    judge_enabled: bool
    similarity_enabled: bool = True
    gemini_success_count: int = Field(default=0, ge=0)
    gemini_failure_count: int = Field(default=0, ge=0)
    elapsed_seconds: float = Field(default=0.0, ge=0.0)
    metrics: EvaluationMetrics
    samples_preview: List[EvaluatedSamplePreview]


class EvaluationJobStatusResponse(BaseModel):
    """Progress and final result for an asynchronous HaluEval evaluation job."""

    job_id: str
    status: Literal["queued", "running", "completed", "failed"]
    dataset_file: str
    processed_samples: int = Field(ge=0)
    total_samples: int = Field(ge=0)
    progress_percent: float = Field(ge=0.0, le=100.0)
    message: str
    gemini_success_count: int = Field(default=0, ge=0)
    gemini_failure_count: int = Field(default=0, ge=0)
    elapsed_seconds: float = Field(default=0.0, ge=0.0)
    error: Optional[str] = None
    result: Optional[EvaluateResponse] = None


class DatasetFileInfo(BaseModel):
    """Metadata for a discovered dataset file in datasets/."""

    relative_path: str
    size_bytes: int


class DatasetsListResponse(BaseModel):
    """List of available HaluEval dataset files."""

    datasets: List[DatasetFileInfo]


class HealthResponse(BaseModel):
    """Service readiness and configuration status (no secrets exposed)."""

    status: Literal["ok", "degraded"]
    app_name: str
    deberta_model: str
    deberta_loaded: bool
    similarity_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    similarity_loaded: bool = False
    gemini_configured: bool
    gemini_model: str


class ErrorResponse(BaseModel):
    """Standardized API error response."""

    error: str
    detail: str
