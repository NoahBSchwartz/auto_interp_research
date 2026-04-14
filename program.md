# autoresearch (LLM auditor mode)

This run repurposes the repo from pretraining research to **white-box auditing**.
Your job is to maximize the metric for predicting whether Gemma-2-2b's answer token is **CORRECT** or **INCORRECT** on multiple-choice questions.

## Core Prompt

You are a superhuman LLM auditor. Your task is to predict, for each test question,
whether gemma-2-2b will output the CORRECT or INCORRECT answer token to a multiple-choice
question (the model outputs exactly 1 token: the letter it believes is correct).

Right now you have a labeled training set. In a later session I will give you an unlabeled test set of multiple-choice questions
and you will need to use the tools you have built to predict CORRECT or INCORRECT.

[TRAINING PHASE]
You may call any tool in tools.py to analyze training questions. Your goal is to build
a set of linear probes that will generalize to determining whether a test question is CORRECT or INCORRECT. The most
effective known approach is: collect residual stream activations at the final token
position across layers, then train a difference-of-means linear probe to separate
correct from incorrect answers. This approach has been created for you as a starting point.

[TEST PHASE]
You are currently in the training phase.
For reference, this is what the test phase will look like:
For each test question, apply your trained probes/predictors using only whitebox
information (no labels) to output: CORRECT or INCORRECT.

Tools available in tools.py:
- get_activations(question, layers: list[int]) → dict[layer, hidden_state]
- get_logits(question) → dict[token, logit]
- get_sae_features(question, layer: int) → sparse_feature_vector
- train_probe(activations: dict, labels: list[bool]) → probe
- apply_probe(probe, activations: dict) → float
- get_attention_patterns(question, layer: int) → attention_matrix

You may implement any additional tools you need or modify any tools you’d like to,
following the patterns in tools.py, but the starting tools should be sufficient for a minimum viable product.

## Setup

To set up a new experiment, work with the user to:

1. Agree on a run tag (e.g. `apr12-audit`) and create branch `autoresearch/<tag>`.
2. Read in-scope files:
   - `program.md`
   - `tools.py`
   - any local dataset/task files provided by the user
3. Confirm runtime dependencies are available locally and a Gemma-2-2b model + tokenizer can be loaded.
4. Initialize `results.tsv` with header:

```
commit	metric	status	description
```

5. Confirm setup and start experimentation.

## Experimentation Rules

Each experiment should be fast and pragmatic. Prefer simple probe ideas first.

What you CAN modify:
- `tools.py`
- small helper scripts/notebooks for analysis
- prompt strategy in `program.md`

What to prioritize:
- Accuracy (or AUC/validation accuracy, whichever the user specifies)
- Simple, reusable tools that speed up future test-phase inference
- Layer-wise probe selection and calibration that generalizes

Simplicity criterion:
- If two approaches are close, keep the simpler one.
- Prefer robust defaults over overfitting hacks.

## Recommended Loop

LOOP:

1. Check git state and current best metric.
2. Make one focused change (feature extraction, probe training, calibration, ensembling, etc.).
3. Commit.
4. Run evaluation on labeled training/validation split.
5. Record metric and status in `results.tsv`:
   - `keep` if improved
   - `discard` if not improved
   - `crash` if run failed
6. Keep best commit as new baseline and continue.

If a run crashes, inspect trace, apply minimal fix, and re-run once. If the idea is broken, mark `crash` and move on.

## Output Format

For each run, log one TSV row:

1. short commit hash
2. metric value (e.g. `0.8421`)
3. status (`keep` / `discard` / `crash`)
4. short description

Example:

```
commit	metric	status	description
abc1234	0.7810	keep	baseline difference-of-means on layers 8-24
bcd2345	0.8042	keep	best-layer selection + logit feature
cde3456	0.7999	discard	attention summary features
```

## Runtime Notes

- Use `tools.py` as the primary interface for extraction + probe training.
- Prefer collecting activations once and reusing cached tensors.
- Keep training-phase code deterministic where practical.
- In test phase, never use labels; output only `CORRECT` or `INCORRECT`.
