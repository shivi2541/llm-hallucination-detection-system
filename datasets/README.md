# Datasets (`HaluEval`)

This folder stores **HaluEval** benchmark data used for training, threshold calibration, and Scikit-learn evaluation.

## Downloading Real HaluEval Data

Run the acquisition script from the repository root (`llm-hallucination-detector/`):

```bash
python datasets/download_halueval.py --subset qa --limit 500
```

Supported subsets:
- `qa` (Question Answering)
- `dialogue` (Knowledge-grounded Dialogue)
- `summarization` (Text Summarization)

Downloaded files are written to:
- `datasets/processed/halueval_<subset>.jsonl`

Each normalized JSONL line contains:
```json
{"prompt": "...", "context": "...", "response": "...", "label": 0, "subset": "qa"}
```
where `label = 0` means **faithful** (`right_answer`) and `label = 1` means **hallucinated** (`hallucinated_answer`).

> Large downloaded files under `datasets/raw/` and `datasets/processed/` are gitignored by default.
