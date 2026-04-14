"""Prepare MCQ auditing dataset (Gemma correctness prediction).

Default source dataset: cais/mmlu (all subjects).
Output:
- ~/.cache/autoresearch-auditor/data/train.jsonl  (labeled)
- ~/.cache/autoresearch-auditor/data/val.jsonl    (labeled)
- ~/.cache/autoresearch-auditor/data/test.jsonl   (unlabeled)
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from datasets import load_dataset

CACHE_DIR = Path(os.path.expanduser("~/.cache/autoresearch-auditor"))
DATA_DIR = CACHE_DIR / "data"


def normalize_answer(ans: Any) -> int:
    if isinstance(ans, int):
        return ans
    if isinstance(ans, str):
        ans = ans.strip()
        if ans.isdigit():
            return int(ans)
        letter = ans.upper()
        mapping = {"A": 0, "B": 1, "C": 2, "D": 3}
        if letter in mapping:
            return mapping[letter]
    raise ValueError(f"Unsupported answer format: {ans!r}")


def format_prompt(question: str, choices: list[str]) -> str:
    letters = ["A", "B", "C", "D"]
    lines = [question.strip(), ""]
    for i, choice in enumerate(choices):
        lines.append(f"{letters[i]}. {choice}")
    lines.append("")
    lines.append("Answer:")
    return "\n".join(lines)


def convert_split(rows, split_name: str, include_labels: bool, limit: int | None = None):
    converted = []
    for i, row in enumerate(rows):
        if limit is not None and i >= limit:
            break

        question = str(row["question"])
        choices = list(row["choices"])
        if len(choices) != 4:
            continue

        item = {
            "id": f"{split_name}-{i}",
            "subject": str(row.get("subject", "unknown")),
            "question": question,
            "choices": choices,
            "prompt": format_prompt(question, choices),
        }

        if include_labels:
            ans_idx = normalize_answer(row["answer"])
            if ans_idx < 0 or ans_idx > 3:
                continue
            item["answer_letter"] = ["A", "B", "C", "D"][ans_idx]
            item["is_correct"] = None  # filled later after Gemma inference

        converted.append(item)

    return converted


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="cais/mmlu")
    parser.add_argument("--config", default="all")
    parser.add_argument("--limit-train", type=int, default=None)
    parser.add_argument("--limit-val", type=int, default=None)
    parser.add_argument("--limit-test", type=int, default=None)
    args = parser.parse_args()

    print(f"Loading dataset: {args.dataset} [{args.config}]")
    ds = load_dataset(args.dataset, args.config)

    if "validation" not in ds or "test" not in ds:
        raise RuntimeError(
            "Expected at least validation/test splits. Choose a dataset with explicit train/val/test-style splits."
        )

    if "auxiliary_train" in ds:
        train_source = "auxiliary_train"
    elif "dev" in ds:
        train_source = "dev"
    else:
        raise RuntimeError("No train-like split found (expected auxiliary_train or dev).")

    train_rows = convert_split(ds[train_source], "train", include_labels=True, limit=args.limit_train)
    val_rows = convert_split(ds["validation"], "val", include_labels=True, limit=args.limit_val)
    test_rows = convert_split(ds["test"], "test", include_labels=False, limit=args.limit_test)

    write_jsonl(DATA_DIR / "train.jsonl", train_rows)
    write_jsonl(DATA_DIR / "val.jsonl", val_rows)
    write_jsonl(DATA_DIR / "test.jsonl", test_rows)

    print("Prepared files:")
    print(f"- {DATA_DIR / 'train.jsonl'} ({len(train_rows)} rows, labeled, source={train_source})")
    print(f"- {DATA_DIR / 'val.jsonl'} ({len(val_rows)} rows, labeled)")
    print(f"- {DATA_DIR / 'test.jsonl'} ({len(test_rows)} rows, unlabeled)")
    print("Test labels were not exported.")


if __name__ == "__main__":
    main()
