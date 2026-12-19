"""Tests for HaluEval dataset row normalization."""

from download_halueval import normalize_row


def test_normalize_qa_row() -> None:
    row = {
        "knowledge": "Mars is the fourth planet from the Sun.",
        "question": "Which planet is fourth from the Sun?",
        "right_answer": "Mars",
        "hallucinated_answer": "Jupiter",
    }
    items = normalize_row(row, "qa")
    assert len(items) == 2
    assert items[0]["label"] == 0
    assert items[0]["response"] == "Mars"
    assert items[1]["label"] == 1
    assert items[1]["response"] == "Jupiter"


def test_normalize_summarization_row() -> None:
    row = {
        "document": "The train arrived at 9 AM.",
        "right_summary": "The train arrived at 9 AM.",
        "hallucinated_summary": "The train arrived at midnight.",
    }
    items = normalize_row(row, "summarization")
    assert len(items) == 2
    assert items[0]["label"] == 0
    assert items[1]["label"] == 1


def test_normalize_prelabeled_dialogue_and_summarization() -> None:
    dialogue_row = {
        "knowledge": "Cats sleep 12-16 hours a day.",
        "dialogue_history": "How much do cats sleep?",
        "response": "Cats sleep around 2 hours a day.",
        "hallucination": "yes",
    }
    d_items = normalize_row(dialogue_row, "dialogue")
    assert len(d_items) == 1
    assert d_items[0]["label"] == 1
    assert d_items[0]["response"] == "Cats sleep around 2 hours a day."

    sum_row = {
        "document": "The store opens at 8 AM.",
        "summary": "The store opens at 8 AM.",
        "hallucination": "no",
    }
    s_items = normalize_row(sum_row, "summarization")
    assert len(s_items) == 1
    assert s_items[0]["label"] == 0
