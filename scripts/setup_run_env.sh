#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

mkdir -p .runner-home
export HOME="$REPO_ROOT/.runner-home"
export HF_HOME="$HOME/.cache/huggingface"
export TRANSFORMERS_CACHE="$HF_HOME"

uv sync

echo "Runner environment ready."
echo "HOME=$HOME"
echo "HF_HOME=$HF_HOME"
