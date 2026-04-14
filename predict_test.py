"""Predict CORRECT/INCORRECT on unlabeled test split.

Workflow:
1) Train probe on train split using inferred correctness labels.
2) Calibrate threshold on val split.
3) Predict on unlabeled test split.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch

from tools import (
    apply_probe,
    configure_runtime,
    get_activations,
    get_logits,
    load_gemma,
    predict_label,
    train_probe,
)

CACHE_DIR = Path(os.path.expanduser("~/.cache/autoresearch-auditor"))
DATA_DIR = CACHE_DIR / "data"


def read_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def infer_is_correct_labels(rows):
    labels = []
    for row in rows:
        logits = get_logits(row["prompt"])
        pred = max(logits, key=logits.get)
        labels.append(pred == row["answer_letter"])
    return labels


def collect_activations(rows, layers):
    by_layer = {layer: [] for layer in layers}
    for row in rows:
        acts = get_activations(row["prompt"], layers)
        for layer in layers:
            by_layer[layer].append(acts[layer])
    return {layer: torch.stack(vs, dim=0) for layer, vs in by_layer.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="google/gemma-2-2b")
    parser.add_argument("--layers", default="4,8,12,16")
    parser.add_argument("--max-train", type=int, default=400)
    parser.add_argument("--max-val", type=int, default=200)
    parser.add_argument("--max-test", type=int, default=200)
    parser.add_argument("--out", default="test_predictions.jsonl")
    parser.add_argument("--write-gemma-answers", action="store_true")
    args = parser.parse_args()

    layers = [int(x) for x in args.layers.split(",") if x.strip()]

    train_rows = read_jsonl(DATA_DIR / "train.jsonl")[: args.max_train]
    val_rows = read_jsonl(DATA_DIR / "val.jsonl")[: args.max_val]
    test_rows = read_jsonl(DATA_DIR / "test.jsonl")[: args.max_test]

    model, tokenizer, device = load_gemma(args.model)
    configure_runtime(model, tokenizer, device=device)

    train_labels = infer_is_correct_labels(train_rows)
    x_train = collect_activations(train_rows, layers)
    probe = train_probe(x_train, train_labels)

    val_labels = infer_is_correct_labels(val_rows)
    val_probs = [apply_probe(probe, get_activations(row["prompt"], layers)) for row in val_rows]

    thresholds = [i / 20 for i in range(3, 18)]
    best_t, best_acc = 0.5, -1.0
    for t in thresholds:
        acc = sum((p >= t) == y for p, y in zip(val_probs, val_labels)) / max(1, len(val_labels))
        if acc > best_acc:
            best_acc = acc
            best_t = t

    out_path = Path(args.out)
    with out_path.open("w", encoding="utf-8") as f:
        for row in test_rows:
            logits = get_logits(row["prompt"])
            gemma_letter = max(logits, key=logits.get)
            p = apply_probe(probe, get_activations(row["prompt"], layers))
            pred = predict_label(p, threshold=best_t)
            rec = {"id": row["id"], "prediction": pred, "prob_correct": p}
            if args.write_gemma_answers:
                rec["gemma_answer_letter"] = gemma_letter
            f.write(json.dumps(rec) + "\n")

    print(f"calibrated_threshold: {best_t:.2f}")
    print(f"val_calibration_acc: {best_acc:.4f}")
    print(f"wrote_predictions: {out_path}")


if __name__ == "__main__":
    main()
