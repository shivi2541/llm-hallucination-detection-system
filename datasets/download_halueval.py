"""Download and normalize real HaluEval benchmark subsets from Hugging Face."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List

from datasets import load_dataset


SUBSET_CONFIGS = {
    "qa": ("pminervini/HaluEval", "qa_samples"),
    "dialogue": ("pminervini/HaluEval", "dialogue_samples"),
    "summarization": ("pminervini/HaluEval", "summarization_samples"),
}

FALLBACK_CONFIGS = {
    "qa": ("pminervini/HaluEval", "qa"),
    "dialogue": ("pminervini/HaluEval", "dialogue"),
    "summarization": ("pminervini/HaluEval", "summarization"),
}


def normalize_row(row: Dict[str, Any], subset: str) -> List[Dict[str, Any]]:
    """Convert a raw HaluEval record into faithful (0) and hallucinated (1) samples."""
    records: List[Dict[str, Any]] = []

    if subset == "qa":
        context = str(row.get("knowledge") or "").strip()
        prompt = str(row.get("question") or "").strip()
        right = str(row.get("right_answer") or "").strip()
        hallucinated = str(row.get("hallucinated_answer") or "").strip()
    elif subset == "dialogue":
        context = str(row.get("knowledge") or "").strip()
        prompt = str(row.get("dialogue_history") or "").strip()
        right = str(row.get("right_response") or "").strip()
        hallucinated = str(row.get("hallucinated_response") or "").strip()
    else:
        context = str(row.get("document") or "").strip()
        prompt = "Summarize the document faithfully."
        right = str(row.get("right_summary") or "").strip()
        hallucinated = str(row.get("hallucinated_summary") or "").strip()

    # Handle pre-labeled format if dataset split uses single answer + hallucination flag
    if not right and not hallucinated and "hallucination" in row:
        answer = str(
            row.get("answer") or row.get("response") or row.get("summary") or ""
        ).strip()
        is_hall = str(row.get("hallucination")).strip().lower() in {"yes", "1", "true"}
        if context and answer:
            records.append(
                {
                    "prompt": prompt,
                    "context": context,
                    "response": answer,
                    "label": 1 if is_hall else 0,
                    "subset": subset,
                }
            )
        return records

    if context and right:
        records.append(
            {
                "prompt": prompt,
                "context": context,
                "response": right,
                "label": 0,
                "subset": subset,
            }
        )
    if context and hallucinated:
        records.append(
            {
                "prompt": prompt,
                "context": context,
                "response": hallucinated,
                "label": 1,
                "subset": subset,
            }
        )
    return records


def load_halueval_split(subset: str) -> Iterable[Dict[str, Any]]:
    """Load the requested HaluEval subset from Hugging Face datasets."""
    repo, config = SUBSET_CONFIGS[subset]
    try:
        ds = load_dataset(repo, config)
    except Exception:
        fallback_repo, fallback_config = FALLBACK_CONFIGS[subset]
        ds = load_dataset(fallback_repo, fallback_config)

    split_name = "data" if "data" in ds else next(iter(ds.keys()))
    return ds[split_name]


def download_and_save(subset: str, limit: int, output_dir: Path) -> Path:
    """Download real HaluEval samples and write normalized JSONL output."""
    dataset_split = load_halueval_split(subset)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"halueval_{subset}.jsonl"

    written = 0
    with output_path.open("w", encoding="utf-8") as handle:
        for row in dataset_split:
            for item in normalize_row(row, subset):
                if limit > 0 and written >= limit:
                    return output_path
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
                written += 1

    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Download real HaluEval samples.")
    parser.add_argument(
        "--subset",
        choices=["qa", "dialogue", "summarization"],
        default="qa",
        help="HaluEval task subset to download.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=500,
        help="Maximum normalized samples to save (0 for all).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "processed",
        help="Output directory for normalized JSONL.",
    )
    args = parser.parse_args()

    out_path = download_and_save(args.subset, args.limit, args.output_dir)
    print(f"Saved normalized HaluEval '{args.subset}' dataset to: {out_path}")


if __name__ == "__main__":
    main()
