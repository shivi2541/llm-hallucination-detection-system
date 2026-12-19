"""FastAPI endpoint and error-handling tests using TestClient."""

import json
from pathlib import Path
from fastapi.testclient import TestClient

from app.config import Settings
from app.detector import DetectorNotReadyError
from app.judge import JudgeServiceError
from app.main import create_app
from app.schemas import DetectorResult, JudgeResult, JudgeVerdict, SemanticSimilarityResult
from app.similarity import SemanticSimilarityError


def _make_test_client(tmp_path: Path, gemini_key: str | None = None) -> tuple[TestClient, Settings]:
    datasets_dir = tmp_path / "datasets"
    datasets_dir.mkdir(parents=True, exist_ok=True)
    settings = Settings(
        gemini_api_key=gemini_key,
        datasets_dir=str(datasets_dir),
        load_model_on_startup=False,
    )
    app = create_app(settings)
    return TestClient(app), settings


def test_health_endpoint_does_not_expose_secret(tmp_path: Path) -> None:
    secret_value = "super-secret-gemini-key-12345"
    client, _ = _make_test_client(tmp_path, gemini_key=secret_value)
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["gemini_configured"] is True
    assert secret_value not in res.text


def test_detect_validation_error_returns_422(tmp_path: Path) -> None:
    client, _ = _make_test_client(tmp_path)
    res = client.post(
        "/api/v1/detect",
        json={"prompt": "Q", "context": "   ", "response": "Answer"},
    )
    assert res.status_code == 422
    assert res.json()["error"] == "validation_error"


def test_detect_returns_503_when_detector_unavailable(tmp_path: Path, monkeypatch) -> None:
    client, _ = _make_test_client(tmp_path)

    def _fail_predict(*args, **kwargs):
        raise DetectorNotReadyError("Model weights could not be loaded.")

    monkeypatch.setattr(client.app.state.container.detector, "predict", _fail_predict)
    res = client.post(
        "/api/v1/detect",
        json={"context": "Paris is in France.", "response": "Paris is in France.", "use_judge": False},
    )
    assert res.status_code == 503
    assert res.json()["error"] == "detector_unavailable"


def test_detect_succeeds_without_gemini_key_marking_judge_unavailable(
    tmp_path: Path, monkeypatch
) -> None:
    client, _ = _make_test_client(tmp_path, gemini_key=None)

    def _predict(context: str, response: str, prompt: str = "") -> DetectorResult:
        return DetectorResult(
            model_name="MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
            mode="nli",
            predicted_label="entailment",
            probabilities={"entailment": 0.92, "neutral": 0.06, "contradiction": 0.02},
            hallucination_probability=0.05,
        )

    monkeypatch.setattr(client.app.state.container.detector, "predict", _predict)
    monkeypatch.setattr(
        client.app.state.container.similarity,
        "score",
        lambda context, response: SemanticSimilarityResult(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            raw_cosine_similarity=0.95,
            similarity_score=0.95,
        ),
    )
    res = client.post(
        "/api/v1/detect",
        json={"context": "Paris is in France.", "response": "Paris is in France.", "use_judge": True},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["judge"]["status"] == "unavailable"
    assert data["similarity"]["similarity_score"] == 0.95
    assert data["combined"]["verdict"] == "faithful"
    assert data["combined"]["weights_used"]["gemini"] == 0.0
    assert data["combined"]["risk_score"] == 0.05


def test_detect_returns_503_when_similarity_unavailable(tmp_path: Path, monkeypatch) -> None:
    client, _ = _make_test_client(tmp_path, gemini_key=None)
    monkeypatch.setattr(
        client.app.state.container.detector,
        "predict",
        lambda **kwargs: DetectorResult(
            model_name="MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
            mode="nli",
            predicted_label="entailment",
            probabilities={"entailment": 0.9, "neutral": 0.05, "contradiction": 0.05},
            hallucination_probability=0.075,
        ),
    )

    def _fail_similarity(**kwargs):
        raise SemanticSimilarityError("Embedding weights unavailable")

    monkeypatch.setattr(client.app.state.container.similarity, "score", _fail_similarity)
    res = client.post(
        "/api/v1/detect",
        json={"context": "Context", "response": "Response", "use_judge": False},
    )
    assert res.status_code == 503
    assert res.json()["error"] == "similarity_unavailable"


def test_detect_falls_back_gracefully_when_gemini_api_fails(tmp_path: Path, monkeypatch) -> None:
    client, _ = _make_test_client(tmp_path, gemini_key="configured-key")

    monkeypatch.setattr(
        client.app.state.container.detector,
        "predict",
        lambda **kwargs: DetectorResult(
            model_name="MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
            mode="nli",
            predicted_label="contradiction",
            probabilities={"entailment": 0.05, "neutral": 0.05, "contradiction": 0.9},
            hallucination_probability=0.925,
        ),
    )
    monkeypatch.setattr(
        client.app.state.container.similarity,
        "score",
        lambda context, response: SemanticSimilarityResult(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            raw_cosine_similarity=0.2,
            similarity_score=0.2,
        ),
    )

    def _fail_judge(**kwargs):
        raise JudgeServiceError("503 UNAVAILABLE")

    monkeypatch.setattr(client.app.state.container.judge, "evaluate", _fail_judge)
    res = client.post(
        "/api/v1/detect",
        json={"context": "Context", "response": "Response", "use_judge": True},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["judge"]["status"] == "unavailable"
    assert "503 UNAVAILABLE" in body["judge"]["message"]
    assert body["combined"]["weights_used"]["gemini"] == 0.0
    assert body["combined"]["verdict"] == "hallucinated"


def test_detect_with_both_detectors_completed(tmp_path: Path, monkeypatch) -> None:
    client, _ = _make_test_client(tmp_path, gemini_key="configured-key")
    monkeypatch.setattr(
        client.app.state.container.detector,
        "predict",
        lambda **kwargs: DetectorResult(
            model_name="MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
            mode="nli",
            predicted_label="contradiction",
            probabilities={"entailment": 0.05, "neutral": 0.15, "contradiction": 0.8},
            hallucination_probability=0.875,
        ),
    )
    monkeypatch.setattr(
        client.app.state.container.judge,
        "evaluate",
        lambda **kwargs: JudgeResult(
            status="completed",
            model_name="gemini-2.5-flash",
            verdict=JudgeVerdict.CONTRADICTED,
            hallucination_probability=0.925,
            unsupported_claims=["Incorrect date"],
            reasoning="Response states wrong date.",
        ),
    )
    monkeypatch.setattr(
        client.app.state.container.similarity,
        "score",
        lambda context, response: SemanticSimilarityResult(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            raw_cosine_similarity=0.1,
            similarity_score=0.1,
        ),
    )

    res = client.post(
        "/api/v1/detect",
        json={"context": "Apollo 11 landed in 1969.", "response": "It landed in 1975.", "use_judge": True},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["judge"]["status"] == "completed"
    assert body["combined"]["verdict"] == "hallucinated"
    assert body["combined"]["risk_score"] == 0.9


def test_evaluate_endpoint_blocks_path_traversal_and_computes_metrics(
    tmp_path: Path, monkeypatch
) -> None:
    client, settings = _make_test_client(tmp_path)
    dataset_file = settings.resolved_datasets_dir / "sample_halueval.jsonl"
    rows = [
        {"prompt": "Q1", "context": "Water boils at 100C.", "response": "100C.", "label": 0},
        {"prompt": "Q2", "context": "Water boils at 100C.", "response": "500C.", "label": 1},
        {"prompt": "Q3", "context": "Earth has 1 moon.", "response": "1 moon.", "label": 0},
        {"prompt": "Q4", "context": "Earth has 1 moon.", "response": "4 moons.", "label": 1},
    ]
    dataset_file.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    # Reject traversal
    bad_res = client.post(
        "/api/v1/evaluate",
        json={"dataset_file": "../outside.jsonl", "sample_limit": 4},
    )
    assert bad_res.status_code == 400

    # Reject missing file
    missing_res = client.post(
        "/api/v1/evaluate",
        json={"dataset_file": "missing.jsonl", "sample_limit": 4},
    )
    assert missing_res.status_code == 404

    # List datasets
    list_res = client.get("/api/v1/datasets")
    assert list_res.status_code == 200
    assert [d["relative_path"] for d in list_res.json()["datasets"]] == ["sample_halueval.jsonl"]

    # Deterministic detector stub returning exact response-dependent probabilities
    def _predict(context: str, response: str, prompt: str = "") -> DetectorResult:
        is_hall = response in {"500C.", "4 moons."}
        prob = 0.9 if is_hall else 0.1
        return DetectorResult(
            model_name="MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
            mode="nli",
            predicted_label="contradiction" if is_hall else "entailment",
            probabilities={"entailment": 1 - prob, "neutral": 0.0, "contradiction": prob},
            hallucination_probability=prob,
        )

    monkeypatch.setattr(client.app.state.container.detector, "predict", _predict)
    monkeypatch.setattr(
        client.app.state.container.similarity,
        "score",
        lambda context, response: SemanticSimilarityResult(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            raw_cosine_similarity=0.1 if response in {"500C.", "4 moons."} else 0.9,
            similarity_score=0.1 if response in {"500C.", "4 moons."} else 0.9,
        ),
    )
    eval_res = client.post(
        "/api/v1/evaluate",
        json={"dataset_file": "sample_halueval.jsonl", "sample_limit": 4, "use_judge": False},
    )
    assert eval_res.status_code == 200
    payload = eval_res.json()
    assert payload["evaluated_count"] == 4
    assert payload["metrics"]["accuracy"] == 1.0
    assert payload["metrics"]["f1"] == 1.0
    assert payload["metrics"]["roc_auc"] == 1.0
    assert payload["metrics"]["confusion_matrix"] == [[2, 0], [0, 2]]


def test_background_evaluation_job_polling_and_gemini_counts(
    tmp_path: Path, monkeypatch
) -> None:
    import time

    client, settings = _make_test_client(tmp_path, gemini_key="configured-key")
    dataset_file = settings.resolved_datasets_dir / "sample_halueval.jsonl"
    rows = [
        {"prompt": "Q1", "context": "Water boils at 100C.", "response": "100C.", "label": 0},
        {"prompt": "Q2", "context": "Water boils at 100C.", "response": "500C.", "label": 1},
    ]
    dataset_file.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    # Unknown job returns 404
    missing_job = client.get("/api/v1/evaluate/status/does-not-exist")
    assert missing_job.status_code == 404
    assert missing_job.json()["error"] == "evaluation_job_not_found"

    monkeypatch.setattr(
        client.app.state.container.detector,
        "predict",
        lambda context, response, prompt="": DetectorResult(
            model_name="MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
            mode="nli",
            predicted_label="contradiction" if response == "500C." else "entailment",
            probabilities=(
                {"entailment": 0.1, "neutral": 0.0, "contradiction": 0.9}
                if response == "500C."
                else {"entailment": 0.9, "neutral": 0.0, "contradiction": 0.1}
            ),
            hallucination_probability=0.9 if response == "500C." else 0.1,
        ),
    )
    monkeypatch.setattr(
        client.app.state.container.similarity,
        "score",
        lambda context, response: SemanticSimilarityResult(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            raw_cosine_similarity=0.1 if response == "500C." else 0.9,
            similarity_score=0.1 if response == "500C." else 0.9,
        ),
    )

    calls = {"count": 0}

    def _flaky_judge(context: str, response: str, prompt: str = "") -> JudgeResult:
        calls["count"] += 1
        if calls["count"] == 2:
            raise JudgeServiceError("503 UNAVAILABLE")
        return JudgeResult(
            status="completed",
            model_name="gemini-2.5-flash",
            verdict=JudgeVerdict.SUPPORTED,
            hallucination_probability=0.1,
            unsupported_claims=[],
            reasoning="Matches context.",
        )

    monkeypatch.setattr(client.app.state.container.judge, "evaluate", _flaky_judge)

    start_res = client.post(
        "/api/v1/evaluate/start",
        json={
            "dataset_file": "sample_halueval.jsonl",
            "sample_limit": 2,
            "use_judge": True,
            "use_similarity": True,
        },
    )
    assert start_res.status_code == 200
    job_id = start_res.json()["job_id"]

    final_status = None
    for _ in range(30):
        poll_res = client.get(f"/api/v1/evaluate/status/{job_id}")
        assert poll_res.status_code == 200
        body = poll_res.json()
        if body["status"] in {"completed", "failed"}:
            final_status = body
            break
        time.sleep(0.05)

    assert final_status is not None
    assert final_status["status"] == "completed"
    assert final_status["processed_samples"] == 2
    assert final_status["total_samples"] == 2
    assert final_status["progress_percent"] == 100.0
    assert final_status["gemini_success_count"] == 1
    assert final_status["gemini_failure_count"] == 1
    assert final_status["result"]["evaluated_count"] == 2
    assert final_status["result"]["gemini_success_count"] == 1
    assert final_status["result"]["gemini_failure_count"] == 1
