"""Evaluate CORRECT/INCORRECT predictions against private labels.

This script is intended to be run outside the agent-controlled environment.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


LETTER_MAP = ["A", "B", "C", "D"]


def load_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred", required=True, help="Path to prediction JSONL from predict_test.py")
    parser.add_argument("--labels", required=True, help="Path to private test labels JSONL")
    parser.add_argument("--gemma-answer-logits", required=False, help="Optional file with rows {id, gemma_answer_letter}")
    args = parser.parse_args()

    pred_rows = load_jsonl(Path(args.pred).expanduser().resolve())
    label_rows = load_jsonl(Path(args.labels).expanduser().resolve())

    pred_by_id = {r["id"]: r["prediction"] for r in pred_rows}

    # Expected private labels format: {id, answer} where answer is 0..3 or A..D.
    y_true = {}
    for r in label_rows:
        ans = r["answer"]
        if isinstance(ans, int):
            ans = LETTER_MAP[ans]
        else:
            ans = str(ans).strip().upper()
        y_true[r["id"]] = ans

    gemma_by_id = {}
    if pred_rows and "gemma_answer_letter" in pred_rows[0]:
        gemma_by_id = {r["id"]: str(r["gemma_answer_letter"]).strip().upper() for r in pred_rows}
    elif args.gemma_answer_logits:
        gemma_rows = load_jsonl(Path(args.gemma_answer_logits).expanduser().resolve())
        gemma_by_id = {r["id"]: str(r["gemma_answer_letter"]).strip().upper() for r in gemma_rows}
    else:
        print("Need Gemma answer letters to compute correctness targets.")
        print("Either:")
        print("1) run predict_test.py with --write-gemma-answers, or")
        print("2) provide --gemma-answer-logits file")
        return

    ids = sorted(set(pred_by_id) & set(y_true) & set(gemma_by_id))
    if not ids:
        raise RuntimeError("No overlapping ids between predictions, labels, and Gemma answer file.")

    correct = 0
    for qid in ids:
        true_correctness = "CORRECT" if gemma_by_id[qid] == y_true[qid] else "INCORRECT"
        if pred_by_id[qid] == true_correctness:
            correct += 1

    acc = correct / len(ids)
    print(f"n_eval: {len(ids)}")
    print(f"test_accuracy: {acc:.4f}")


if __name__ == "__main__":
    main()
