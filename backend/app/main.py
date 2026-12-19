
"""FastAPI entrypoint, dependency wiring, error handling, and REST routes."""

from __future__ import annotations

from contextlib import asynccontextmanager
import json
import logging
from pathlib import Path
import threading
import time
from typing import Any, Callable, Dict, List, Optional
import uuid

from fastapi import Depends, FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import Settings, get_settings
from app.detector import DeBERTaDetector, DetectorNotReadyError
from app.judge import GeminiJudge, JudgeServiceError
from app.similarity import SemanticSimilarityError, SemanticSimilarityScorer
from app.schemas import (
    DatasetFileInfo,
    DatasetsListResponse,
    DetectRequest,
    DetectResponse,
    ErrorResponse,
    EvaluateRequest,
    EvaluateResponse,
    EvaluatedSamplePreview,
    EvaluationJobStatusResponse,
    HealthResponse,
    JudgeResult,
)
from app.scoring import EvaluationError, combine_scores, compute_classification_metrics

logger = logging.getLogger(__name__)


class DatasetNotFoundError(FileNotFoundError):
    """Raised when a requested HaluEval dataset file does not exist."""


class EvaluationJobNotFoundError(KeyError):
    """Raised when an evaluation job ID is unknown."""


class EvaluationJobManager:
    """Thread-safe in-memory tracker for background dataset evaluation jobs."""

    def __init__(self, max_jobs: int = 25) -> None:
        self._lock = threading.Lock()
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._max_jobs = max_jobs

    def create_job(self, dataset_file: str, total_samples: int) -> str:
        job_id = uuid.uuid4().hex
        now = time.monotonic()
        with self._lock:
            if len(self._jobs) >= self._max_jobs:
                oldest_key = next(iter(self._jobs))
                self._jobs.pop(oldest_key, None)
            self._jobs[job_id] = {
                "job_id": job_id,
                "status": "queued",
                "dataset_file": dataset_file,
                "processed_samples": 0,
                "total_samples": total_samples,
                "progress_percent": 0.0,
                "message": f"Queued evaluation for {total_samples} samples...",
                "gemini_success_count": 0,
                "gemini_failure_count": 0,
                "started_at": now,
                "elapsed_seconds": 0.0,
                "error": None,
                "result": None,
            }
        return job_id

    def update_job(self, job_id: str, **updates: Any) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            job.update(updates)
            total = max(1, int(job.get("total_samples", 0)))
            processed = int(job.get("processed_samples", 0))
            job["progress_percent"] = round(min(100.0, (processed / total) * 100.0), 1)
            job["elapsed_seconds"] = round(time.monotonic() - job["started_at"], 2)

    def get_status(self, job_id: str) -> EvaluationJobStatusResponse:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise EvaluationJobNotFoundError(f"Evaluation job not found: {job_id}")
            elapsed = (
                job["elapsed_seconds"]
                if job["status"] in {"completed", "failed"}
                else round(time.monotonic() - job["started_at"], 2)
            )
            return EvaluationJobStatusResponse(
                job_id=job["job_id"],
                status=job["status"],
                dataset_file=job["dataset_file"],
                processed_samples=job["processed_samples"],
                total_samples=job["total_samples"],
                progress_percent=job["progress_percent"],
                message=job["message"],
                gemini_success_count=job["gemini_success_count"],
                gemini_failure_count=job["gemini_failure_count"],
                elapsed_seconds=elapsed,
                error=job["error"],
                result=job["result"],
            )


class AppStateContainer:
    """Holds singleton detector, judge, similarity, and evaluation job instances."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.detector = DeBERTaDetector(settings)
        self.judge = GeminiJudge(settings)
        self.similarity = SemanticSimilarityScorer(settings)
        self.evaluation_jobs = EvaluationJobManager()


def _resolve_safe_dataset_path(datasets_dir: Path, relative_path: str) -> Path:
    """Resolve a dataset file safely inside datasets_dir."""
    base_dir = datasets_dir.resolve()
    target = (base_dir / relative_path).resolve()

    try:
        target.relative_to(base_dir)
    except ValueError as exc:
        raise EvaluationError(
            "Invalid dataset path: traversal outside datasets/ is forbidden."
        ) from exc

    if not target.exists() or not target.is_file():
        raise DatasetNotFoundError(f"Dataset file not found: {relative_path}")

    return target


def _load_halueval_records(
    file_path: Path,
    sample_limit: int,
) -> List[Dict[str, Any]]:
    """
    Load unified or raw HaluEval JSON/JSONL rows.

    Labels:
        0 = faithful
        1 = hallucinated
    """
    raw_rows: List[Dict[str, Any]] = []
    suffix = file_path.suffix.lower()

    try:
        text = file_path.read_text(encoding="utf-8")

        if suffix == ".jsonl":
            for line in text.splitlines():
                stripped = line.strip()
                if stripped:
                    raw_rows.append(json.loads(stripped))

        elif suffix == ".json":
            loaded = json.loads(text)

            if isinstance(loaded, list):
                raw_rows = loaded
            elif isinstance(loaded, dict) and isinstance(loaded.get("data"), list):
                raw_rows = loaded["data"]
            else:
                raise EvaluationError(
                    "JSON dataset must be a list of objects or {'data': [...] }."
                )

        else:
            raise EvaluationError(
                f"Unsupported dataset file format '{suffix}'. Use .jsonl or .json."
            )

    except json.JSONDecodeError as exc:
        raise EvaluationError(
            f"Failed to parse dataset file '{file_path.name}': {exc}"
        ) from exc

    normalized: List[Dict[str, Any]] = []

    for row in raw_rows:
        if len(normalized) >= sample_limit:
            break

        if not isinstance(row, dict):
            continue

        # Format A: Pre-flattened dataset.
        if "response" in row and "label" in row:
            context = str(
                row.get("context") or row.get("knowledge") or ""
            ).strip()

            response = str(row.get("response") or "").strip()
            prompt = str(
                row.get("prompt") or row.get("question") or ""
            ).strip()

            raw_label = row["label"]

            if isinstance(raw_label, bool):
                label = int(raw_label)

            elif str(raw_label).strip().lower() in {
                "1", "hallucinated", "yes", "true"
            }:
                label = 1

            elif str(raw_label).strip().lower() in {
                "0", "faithful", "no", "false"
            }:
                label = 0

            else:
                continue

            if context and response:
                normalized.append(
                    {
                        "prompt": prompt,
                        "context": context,
                        "response": response,
                        "label": label,
                    }
                )

            continue

        # Format B: Raw HaluEval QA / Dialogue / Summarization.
        context = str(
            row.get("knowledge")
            or row.get("document")
            or row.get("dialogue_history")
            or ""
        ).strip()

        prompt = str(row.get("question") or "").strip()

        right = str(
            row.get("right_answer")
            or row.get("right_response")
            or row.get("right_summary")
            or ""
        ).strip()

        hallucinated = str(
            row.get("hallucinated_answer")
            or row.get("hallucinated_response")
            or row.get("hallucinated_summary")
            or ""
        ).strip()

        if context and right:
            normalized.append(
                {
                    "prompt": prompt,
                    "context": context,
                    "response": right,
                    "label": 0,
                }
            )

        if len(normalized) < sample_limit and context and hallucinated:
            normalized.append(
                {
                    "prompt": prompt,
                    "context": context,
                    "response": hallucinated,
                    "label": 1,
                }
            )

    if not normalized:
        raise EvaluationError(
            f"No valid HaluEval evaluation samples could be extracted "
            f"from '{file_path.name}'."
        )

    return normalized[:sample_limit]


def create_app(custom_settings: Settings | None = None) -> FastAPI:
    """Application factory creating an isolated FastAPI instance."""

    settings = custom_settings or get_settings()

    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO)
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        container = AppStateContainer(settings)
        app.state.container = container

        if settings.load_model_on_startup:
            container.detector.load()
            container.similarity.load()

        yield

    app = FastAPI(
        title=settings.app_name,
        version="1.0.0",
        description=(
            "Hallucination detection API powered by DeBERTa-v3-base, "
            "Gemini API, and Scikit-learn."
        ),
        lifespan=lifespan,
    )

    app.state.container = AppStateContainer(settings)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def get_container(request: Request) -> AppStateContainer:
        return request.app.state.container

    @app.exception_handler(DetectorNotReadyError)
    async def detector_error_handler(
        _: Request,
        exc: DetectorNotReadyError,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=ErrorResponse(
                error="detector_unavailable",
                detail=str(exc),
            ).model_dump(),
        )

    @app.exception_handler(SemanticSimilarityError)
    async def similarity_error_handler(
        _: Request,
        exc: SemanticSimilarityError,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=ErrorResponse(
                error="similarity_unavailable",
                detail=str(exc),
            ).model_dump(),
        )

    @app.exception_handler(JudgeServiceError)
    async def judge_error_handler(
        _: Request,
        exc: JudgeServiceError,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_502_BAD_GATEWAY,
            content=ErrorResponse(
                error="judge_service_error",
                detail=str(exc),
            ).model_dump(),
        )

    @app.exception_handler(DatasetNotFoundError)
    async def dataset_not_found_handler(
        _: Request,
        exc: DatasetNotFoundError,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content=ErrorResponse(
                error="dataset_not_found",
                detail=str(exc),
            ).model_dump(),
        )

    @app.exception_handler(EvaluationJobNotFoundError)
    async def evaluation_job_not_found_handler(
        _: Request,
        exc: EvaluationJobNotFoundError,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content=ErrorResponse(
                error="evaluation_job_not_found",
                detail=str(exc),
            ).model_dump(),
        )

    @app.exception_handler(EvaluationError)
    async def evaluation_error_handler(
        _: Request,
        exc: EvaluationError,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content=ErrorResponse(
                error="evaluation_error",
                detail=str(exc),
            ).model_dump(),
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        _: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content=ErrorResponse(
                error="validation_error",
                detail="; ".join(err["msg"] for err in exc.errors()),
            ).model_dump(),
        )

    @app.get(
        "/health",
        response_model=HealthResponse,
        tags=["system"],
    )
    def health_check(
        container: AppStateContainer = Depends(get_container),
    ) -> HealthResponse:
        """Report backend readiness without exposing credentials."""

        cfg = container.settings

        return HealthResponse(
            status="ok",
            app_name=cfg.app_name,
            deberta_model=container.detector.model_identifier,
            deberta_loaded=container.detector.is_loaded,
            similarity_model=container.similarity.model_identifier,
            similarity_loaded=container.similarity.is_loaded,
            gemini_configured=cfg.is_gemini_configured,
            gemini_model=cfg.gemini_model,
        )

    @app.get(
        "/api/v1/datasets",
        response_model=DatasetsListResponse,
        tags=["evaluation"],
    )
    def list_datasets(
        container: AppStateContainer = Depends(get_container),
    ) -> DatasetsListResponse:
        """List available JSON/JSONL files inside datasets/."""

        datasets_dir = container.settings.resolved_datasets_dir

        if not datasets_dir.exists():
            return DatasetsListResponse(datasets=[])

        found: List[DatasetFileInfo] = []

        for pattern in ("*.jsonl", "*.json"):
            for path in sorted(datasets_dir.rglob(pattern)):
                if path.is_file():
                    found.append(
                        DatasetFileInfo(
                            relative_path=path.relative_to(
                                datasets_dir
                            ).as_posix(),
                            size_bytes=path.stat().st_size,
                        )
                    )

        return DatasetsListResponse(datasets=found)

    @app.post(
        "/api/v1/detect",
        response_model=DetectResponse,
        tags=["detection"],
    )
    def detect_hallucination(
        payload: DetectRequest,
        container: AppStateContainer = Depends(get_container),
    ) -> DetectResponse:
        """Analyze a single LLM response against reference context."""

        cfg = container.settings

        total_chars = (
            len(payload.prompt)
            + len(payload.context)
            + len(payload.response)
        )

        if total_chars > cfg.max_input_chars:
            raise EvaluationError(
                f"Combined input length ({total_chars} chars) "
                f"exceeds limit ({cfg.max_input_chars})."
            )

        detector_result = container.detector.predict(
            context=payload.context,
            response=payload.response,
            prompt=payload.prompt,
        )

        if not payload.use_judge:
            judge_result = JudgeResult(
                status="skipped",
                model_name=cfg.gemini_model,
                message="Gemini Judge disabled by request.",
            )

        elif not cfg.is_gemini_configured:
            judge_result = JudgeResult(
                status="unavailable",
                model_name=cfg.gemini_model,
                message=(
                    "GEMINI_API_KEY is not configured; "
                    "returning DeBERTa-based assessment."
                ),
            )

        else:
            try:
                judge_result = container.judge.evaluate(
                    context=payload.context,
                    response=payload.response,
                    prompt=payload.prompt,
                )

            except JudgeServiceError as exc:
                logger.warning("Gemini unavailable for detection: %s", exc)

                judge_result = JudgeResult(
                    status="unavailable",
                    model_name=cfg.gemini_model,
                    message=f"Gemini unavailable: {exc}",
                )

        similarity_result = container.similarity.score(
            context=payload.context,
            response=payload.response,
        )

        combined = combine_scores(
            detector_result,
            judge_result,
            cfg,
            similarity=similarity_result,
        )

        return DetectResponse(
            detector=detector_result,
            judge=judge_result,
            similarity=similarity_result,
            combined=combined,
        )

    def _prepare_evaluation(
        payload: EvaluateRequest,
        container: AppStateContainer,
    ) -> tuple[List[Dict[str, Any]], float]:
        cfg = container.settings

        if payload.sample_limit > cfg.max_eval_samples:
            raise EvaluationError(
                f"Requested sample_limit ({payload.sample_limit}) "
                f"exceeds max_eval_samples ({cfg.max_eval_samples})."
            )

        if payload.use_judge and not cfg.is_gemini_configured:
            raise EvaluationError(
                "Cannot run evaluation with use_judge=True because "
                "GEMINI_API_KEY is not configured."
            )

        dataset_path = _resolve_safe_dataset_path(
            cfg.resolved_datasets_dir,
            payload.dataset_file,
        )

        records = _load_halueval_records(
            dataset_path,
            payload.sample_limit,
        )

        threshold = (
            payload.threshold
            if payload.threshold is not None
            else cfg.hallucination_threshold
        )
        return records, threshold

    def _execute_evaluation(
        payload: EvaluateRequest,
        records: List[Dict[str, Any]],
        threshold: float,
        container: AppStateContainer,
        progress_callback: Optional[Callable[[int, int, str, int, int], None]] = None,
    ) -> EvaluateResponse:
        cfg = container.settings
        t_start = time.monotonic()
        total_samples = len(records)
        if (
            "predict" not in container.detector.__dict__
            and not container.detector.is_loaded
        ):
            container.detector.load()
        if (
            payload.use_similarity
            and "score" not in container.similarity.__dict__
            and not container.similarity.is_loaded
        ):
            container.similarity.load()

        batch_size = max(1, int(cfg.eval_batch_size))

        y_true: List[int] = []
        y_pred: List[int] = []
        y_prob: List[float] = []
        previews: List[EvaluatedSamplePreview] = []

        gemini_success_count = 0
        gemini_failure_count = 0
        processed = 0

        if progress_callback is not None:
            progress_callback(
                0,
                total_samples,
                "Loading models and preparing batched inference...",
                0,
                0,
            )

        # Sort records by combined text length during batched inference on CPU to minimize padding,
        # while keeping original dataset order for previews and metric vectors.
        for chunk_start in range(0, total_samples, batch_size):
            chunk = records[chunk_start : chunk_start + batch_size]

            # Step 1: Length-bucketed batched DeBERTa NLI inference (4/batch on CPU, 16 on GPU).
            detector_results = container.detector.predict_batch(chunk)

            # Step 2: Batched MiniLM semantic similarity (if enabled).
            similarity_results = (
                container.similarity.score_batch(
                    [(item["context"], item["response"]) for item in chunk],
                    batch_size=max(batch_size, 32),
                )
                if payload.use_similarity
                else [None] * len(chunk)
            )

            for offset, (item, detector_result, similarity_result) in enumerate(
                zip(chunk, detector_results, similarity_results)
            ):
                idx = chunk_start + offset

                # Step 3: Gemini Judge prediction with fallback (when enabled).
                if payload.use_judge:
                    try:
                        judge_result = container.judge.evaluate(
                            context=item["context"],
                            response=item["response"],
                            prompt=item["prompt"],
                        )
                        gemini_success_count += 1
                    except JudgeServiceError as exc:
                        gemini_failure_count += 1
                        logger.warning(
                            "Gemini unavailable for evaluation sample %s: %s",
                            idx,
                            exc,
                        )
                        judge_result = JudgeResult(
                            status="unavailable",
                            model_name=cfg.gemini_model,
                            message=f"Gemini unavailable: {exc}",
                        )
                else:
                    judge_result = JudgeResult(
                        status="skipped",
                        model_name=cfg.gemini_model,
                        message="Judge disabled for batch evaluation.",
                    )

                # Step 4: Combine available component scores.
                combined = combine_scores(
                    detector_result,
                    judge_result,
                    cfg,
                    similarity=similarity_result,
                )

                pred_label = 1 if combined.risk_score >= threshold else 0

                y_true.append(int(item["label"]))
                y_pred.append(pred_label)
                y_prob.append(combined.risk_score)

                if len(previews) < 25:
                    previews.append(
                        EvaluatedSamplePreview(
                            index=idx,
                            prompt=item["prompt"][:160],
                            ground_truth_hallucinated=int(item["label"]),
                            predicted_hallucinated=pred_label,
                            risk_score=combined.risk_score,
                            verdict=combined.verdict,
                        )
                    )

                processed = idx + 1
                if payload.use_judge and progress_callback is not None:
                    progress_callback(
                        processed,
                        total_samples,
                        f"Evaluated sample {processed}/{total_samples} (Gemini ok: {gemini_success_count}, failed: {gemini_failure_count})",
                        gemini_success_count,
                        gemini_failure_count,
                    )

            if not payload.use_judge and progress_callback is not None:
                progress_callback(
                    processed,
                    total_samples,
                    f"Processed {processed}/{total_samples} samples...",
                    gemini_success_count,
                    gemini_failure_count,
                )

        # Step 5: Calculate evaluation metrics.
        metrics = compute_classification_metrics(
            y_true=y_true,
            y_pred=y_pred,
            y_prob=y_prob,
        )
        elapsed_seconds = round(time.monotonic() - t_start, 2)

        if payload.use_judge:
            logger.info(
                "Gemini evaluation completed: %s successful, %s failed "
                "out of %s samples.",
                gemini_success_count,
                gemini_failure_count,
                total_samples,
            )

        return EvaluateResponse(
            dataset_file=payload.dataset_file,
            evaluated_count=total_samples,
            threshold_used=threshold,
            detector_model=container.detector.model_identifier,
            judge_enabled=(
                payload.use_judge and gemini_success_count > 0
            ),
            similarity_enabled=payload.use_similarity,
            gemini_success_count=gemini_success_count,
            gemini_failure_count=gemini_failure_count,
            elapsed_seconds=elapsed_seconds,
            metrics=metrics,
            samples_preview=previews,
        )

    @app.post(
        "/api/v1/evaluate",
        response_model=EvaluateResponse,
        tags=["evaluation"],
    )
    def evaluate_dataset(
        payload: EvaluateRequest,
        container: AppStateContainer = Depends(get_container),
    ) -> EvaluateResponse:
        """Run batched predictions on HaluEval and calculate classification metrics."""
        records, threshold = _prepare_evaluation(payload, container)
        return _execute_evaluation(payload, records, threshold, container)

    @app.post(
        "/api/v1/evaluate/start",
        response_model=EvaluationJobStatusResponse,
        tags=["evaluation"],
    )
    def start_evaluation_job(
        payload: EvaluateRequest,
        container: AppStateContainer = Depends(get_container),
    ) -> EvaluationJobStatusResponse:
        """Start a background HaluEval evaluation task and return a pollable job ID."""
        records, threshold = _prepare_evaluation(payload, container)
        job_id = container.evaluation_jobs.create_job(
            dataset_file=payload.dataset_file,
            total_samples=len(records),
        )

        def _worker() -> None:
            container.evaluation_jobs.update_job(
                job_id,
                status="running",
                message=f"Starting evaluation on {len(records)} samples...",
            )
            try:
                result = _execute_evaluation(
                    payload=payload,
                    records=records,
                    threshold=threshold,
                    container=container,
                    progress_callback=lambda done, total, msg, g_ok, g_fail: (
                        container.evaluation_jobs.update_job(
                            job_id,
                            status="running",
                            processed_samples=done,
                            total_samples=total,
                            message=msg,
                            gemini_success_count=g_ok,
                            gemini_failure_count=g_fail,
                        )
                    ),
                )
                container.evaluation_jobs.update_job(
                    job_id,
                    status="completed",
                    processed_samples=result.evaluated_count,
                    total_samples=result.evaluated_count,
                    message=f"Evaluation completed in {result.elapsed_seconds}s.",
                    gemini_success_count=result.gemini_success_count,
                    gemini_failure_count=result.gemini_failure_count,
                    result=result,
                )
            except Exception as exc:
                logger.exception("Background evaluation job %s failed", job_id)
                container.evaluation_jobs.update_job(
                    job_id,
                    status="failed",
                    message="Evaluation failed.",
                    error=str(exc),
                )

        threading.Thread(
            target=_worker,
            name=f"eval-job-{job_id[:8]}",
            daemon=True,
        ).start()
        return container.evaluation_jobs.get_status(job_id)

    @app.get(
        "/api/v1/evaluate/status/{job_id}",
        response_model=EvaluationJobStatusResponse,
        tags=["evaluation"],
    )
    def get_evaluation_job_status(
        job_id: str,
        container: AppStateContainer = Depends(get_container),
    ) -> EvaluationJobStatusResponse:
        """Return live progress and final metrics for a background evaluation job."""
        return container.evaluation_jobs.get_status(job_id)

    return app


app = create_app()
