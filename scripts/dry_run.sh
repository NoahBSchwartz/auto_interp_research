#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

export HOME="$REPO_ROOT/.runner-home"
export HF_HOME="$HOME/.cache/huggingface"
export TRANSFORMERS_CACHE="$HF_HOME"

uv run load_gemma.py --model "${1:-google/gemma-2-2b}"
uv run train.py --model "${1:-google/gemma-2-2b}" --max-train 100 --max-val 100
uv run predict_test.py --model "${1:-google/gemma-2-2b}" --max-train 100 --max-val 100 --max-test 50 --out dry_run_predictions.jsonl

echo "Dry run complete."
