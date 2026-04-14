# autoresearch-auditor

This repo is now focused on one task only: train a white-box auditor that predicts whether **Gemma-2-2B** answers a multiple-choice question **CORRECT** or **INCORRECT**.

## What changed

The old pretraining experiment files were replaced by auditor-specific workflows:

- `prepare.py` prepares an MCQ dataset for auditing (labeled train/val, unlabeled test).
- `tools.py` provides simple activation/logit/probe APIs plus Gemma loading.
- `train.py` runs a fast training-phase baseline using difference-of-means probes.
- `predict_test.py` writes `CORRECT/INCORRECT` predictions for unlabeled test prompts.
- `program.md` contains the merged autonomous-agent prompt for this task.

## Dataset choice

Default dataset: `cais/mmlu` (`all` config).

Why this dataset:
- Native multiple-choice format with exactly 4 options (`A/B/C/D`).
- Large and diverse subject coverage.
- Official `dev`, `validation`, and `test` splits.

Preparation policy for test safety:
- We export **labeled** `train` and `val` JSONL files.
- We export an **unlabeled** `test` JSONL file (answer removed).
- We do **not** export test labels to local prepared artifacts.
- By default, `train` uses MMLU `auxiliary_train` when available (larger and better for probe fitting).

## Quick start

```bash
./scripts/setup_run_env.sh
uv run prepare.py --limit-test 300
uv run train.py
uv run predict_test.py --max-test 300 --write-gemma-answers --out test_predictions.jsonl
```

## Load Gemma manually

You can also run a quick model load check:

```bash
uv run python -c "from tools import load_gemma; load_gemma('google/gemma-2-2b')"
```

Note: Gemma models on Hugging Face require accepting Google's license first.

## Main APIs (`tools.py`)

- `load_gemma(model_id='google/gemma-2-2b') -> (model, tokenizer, device)`
- `configure_runtime(model, tokenizer, ...)`
- `get_activations(question, layers)`
- `get_logits(question)`
- `get_attention_patterns(question, layer)`
- `get_sae_features(question, layer)`
- `train_probe(activations, labels)`
- `apply_probe(probe, activations)`
- `predict_label(prob_correct)`

## Data layout

Prepared files are written to:

- `~/.cache/autoresearch-auditor/data/train.jsonl`
- `~/.cache/autoresearch-auditor/data/val.jsonl`
- `~/.cache/autoresearch-auditor/data/test.jsonl` (no labels)

Each JSONL row includes:

- `id`
- `subject`
- `question`
- `choices`
- `prompt`
- `is_correct` (train/val only)
- `answer_letter` (train/val only)

## Notes

- `train.py` intentionally stays simple and fast.
- Probe training supports any sample count >= 2.
- The baseline metric reported is validation accuracy and AUC.

## Overnight Infrastructure

Use these helper scripts:

- `scripts/setup_run_env.sh`  
  Creates isolated runtime home (`.runner-home`) and installs deps.
- `scripts/dry_run.sh`  
  Runs model load + tiny train + tiny test prediction pass.
- `scripts/export_private_test_labels.py`  
  Exports test labels to a path outside the workspace.
- `scripts/evaluate_private_test.py`  
  Computes final test accuracy from private labels + predictions.

Recommended flow:

```bash
# 1) in repo root
./scripts/setup_run_env.sh
uv run prepare.py --limit-test 300
./scripts/dry_run.sh

# 2) private labels outside workspace (run once)
uv run scripts/export_private_test_labels.py --out ~/private_eval/test_labels_300.jsonl --num 300

# 3) after overnight run, evaluate privately
uv run scripts/evaluate_private_test.py \
  --pred test_predictions.jsonl \
  --labels ~/private_eval/test_labels_300.jsonl
```
