"""Unit tests for Pydantic request/response schemas."""

import pytest
from pydantic import ValidationError

from app.schemas import DetectRequest, EvaluateRequest


def test_detect_request_strips_and_validates_non_empty() -> None:
    req = DetectRequest(
        prompt="  What is the capital?  ",
        context="  France's capital is Paris. ",
        response=" Paris is the capital of France. ",
    )
    assert req.prompt == "What is the capital?"
    assert req.context == "France's capital is Paris."
    assert req.response == "Paris is the capital of France."


@pytest.mark.parametrize(
    "field,value",
    [
        ("context", "   "),
        ("response", "\n\t "),
    ],
)
def test_detect_request_rejects_whitespace_required_fields(field: str, value: str) -> None:
    kwargs = {"context": "Valid context", "response": "Valid response"}
    kwargs[field] = value
    with pytest.raises(ValidationError):
        DetectRequest(**kwargs)


def test_evaluate_request_rejects_invalid_sample_limit() -> None:
    with pytest.raises(ValidationError):
        EvaluateRequest(dataset_file="processed/halueval_qa.jsonl", sample_limit=1)
