"""Training-phase baseline for Gemma correctness auditor.

Pipeline:
1. Load prepared train/val JSONL from ~/.cache/autoresearch-auditor/data.
2. Run Gemma on each prompt, derive labels (is model answer correct).
3. Extract residual activations at chosen layers.
4. Train difference-of-means probes.
5. Report val accuracy + AUC.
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


def answer_from_logits(logits: dict[str, float]) -> str:
    return max(logits, key=logits.get)


def build_labels(rows: list[dict]) -> list[bool]:
    labels = []
    for row in rows:
        logits = get_logits(row["prompt"])
        pred = answer_from_logits(logits)
        labels.append(pred == row["answer_letter"])
    return labels


def collect_activations(rows: list[dict], layers: list[int]):
    by_layer = {layer: [] for layer in layers}
    for row in rows:
        acts = get_activations(row["prompt"], layers)
        for layer in layers:
            by_layer[layer].append(acts[layer])
    return {layer: torch.stack(vs, dim=0) for layer, vs in by_layer.items()}


def evaluate(rows: list[dict], probe, layers: list[int]):
    y = build_labels(rows)
    correct = 0
    scores = []
    for row, target in zip(rows, y):
        acts = get_activations(row["prompt"], layers)
        p = apply_probe(probe, acts)
        pred = p >= 0.5
        scores.append((p, target))
        if pred == target:
            correct += 1
    acc = correct / max(1, len(rows))

    pos = [p for p, t in scores if t]
    neg = [p for p, t in scores if not t]
    if not pos or not neg:
        auc = 0.5
    else:
        wins = 0.0
        for pp in pos:
            for pn in neg:
                if pp > pn:
                    wins += 1.0
                elif pp == pn:
                    wins += 0.5
        auc = wins / (len(pos) * len(neg))

    return acc, auc


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="google/gemma-2-2b")
    parser.add_argument("--layers", default="4,8,12,16")
    parser.add_argument("--max-train", type=int, default=400)
    parser.add_argument("--max-val", type=int, default=200)
    args = parser.parse_args()

    train_path = DATA_DIR / "train.jsonl"
    val_path = DATA_DIR / "val.jsonl"
    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError("Missing prepared data. Run: uv run prepare.py")

    layers = [int(x) for x in args.layers.split(",") if x.strip()]

    print(f"Loading model: {args.model}")
    model, tokenizer, device = load_gemma(args.model)
    configure_runtime(model, tokenizer, device=device)

    train_rows = read_jsonl(train_path)[: args.max_train]
    val_rows = read_jsonl(val_path)[: args.max_val]

    print(f"Building Gemma correctness labels on train rows: {len(train_rows)}")
    train_labels = build_labels(train_rows)

    print("Collecting train activations...")
    train_acts = collect_activations(train_rows, layers)

    probe = train_probe(train_acts, train_labels)

    print("Per-layer train AUC:")
    for layer, auc in sorted(probe.auc_by_layer.items()):
        print(f"  layer {layer:>2}: {auc:.4f}")
    print(f"Best layer: {probe.best_layer}")

    print(f"Evaluating on val rows: {len(val_rows)}")
    val_acc, val_auc = evaluate(val_rows, probe, layers)

    print("---")
    print(f"val_accuracy: {val_acc:.4f}")
    print(f"val_auc:      {val_auc:.4f}")
    print(f"n_train:      {len(train_rows)}")
    print(f"n_val:        {len(val_rows)}")


if __name__ == "__main__":
    main()
