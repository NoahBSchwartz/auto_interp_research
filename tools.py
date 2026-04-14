"""Utilities for auditing multiple-choice correctness with Gemma-style models.

The API is intentionally simple so an agent can quickly run experiments:

- configure_runtime(model, tokenizer, ...)
- get_activations(question, layers)
- get_logits(question)
- get_sae_features(question, layer)
- train_probe(activations, labels)
- apply_probe(probe, activations)
- get_attention_patterns(question, layer)

Notes:
- This file does not download or instantiate a model for you.
- Call ``configure_runtime`` once with your loaded model/tokenizer.
- ``train_probe`` accepts any sample count >= 2 and works per layer.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass
class AuditRuntime:
    model: Any
    tokenizer: Any
    device: str
    answer_tokens: list[str] = field(default_factory=lambda: ["A", "B", "C", "D"])
    answer_token_ids: dict[str, int] = field(default_factory=dict)
    sae_getter: Callable[[str, int], Any] | None = None


@dataclass
class ProbeBundle:
    weights: dict[int, torch.Tensor]
    biases: dict[int, float]
    auc_by_layer: dict[int, float]
    best_layer: int


_RUNTIME: AuditRuntime | None = None


def load_gemma(
    model_id: str = "google/gemma-2-2b",
    device: str | None = None,
    dtype: torch.dtype | None = None,
):
    """Load Gemma model/tokenizer with pragmatic defaults.

    Requires accepted model license on Hugging Face for Gemma repos.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if dtype is None:
        if device == "cuda":
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            dtype = torch.float32

    token = os.environ.get("HF_TOKEN")
    tokenizer = AutoTokenizer.from_pretrained(model_id, token=token)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        token=token,
        device_map="auto" if device == "cuda" else None,
    )
    if device != "cuda":
        model = model.to(device)
    model.eval()
    return model, tokenizer, device


def configure_runtime(
    model: Any,
    tokenizer: Any,
    device: str | None = None,
    answer_tokens: Iterable[str] = ("A", "B", "C", "D"),
    sae_getter: Callable[[str, int], Any] | None = None,
) -> AuditRuntime:
    """Register model/tokenizer objects used by all helper functions."""
    global _RUNTIME

    if device is None:
        if hasattr(model, "device"):
            device = str(model.device)
        else:
            device = "cuda" if torch.cuda.is_available() else "cpu"

    runtime = AuditRuntime(
        model=model,
        tokenizer=tokenizer,
        device=device,
        answer_tokens=list(answer_tokens),
        sae_getter=sae_getter,
    )
    runtime.answer_token_ids = _infer_answer_token_ids(tokenizer, runtime.answer_tokens)
    _RUNTIME = runtime
    return runtime


def get_runtime() -> AuditRuntime:
    if _RUNTIME is None:
        raise RuntimeError("Runtime is not configured. Call configure_runtime(...) first.")
    return _RUNTIME


def _infer_answer_token_ids(tokenizer: Any, answer_tokens: list[str]) -> dict[str, int]:
    ids: dict[str, int] = {}
    for token in answer_tokens:
        token_ids = None
        candidates = [token, f" {token}", f"\n{token}"]

        # HuggingFace tokenizers
        if hasattr(tokenizer, "encode"):
            for cand in candidates:
                try:
                    token_ids = tokenizer.encode(cand, add_special_tokens=False)
                except TypeError:
                    token_ids = tokenizer.encode(cand)
                if token_ids and len(token_ids) == 1:
                    break

        # Fallback for tokenizers with direct single-token API
        if (not token_ids or len(token_ids) != 1) and hasattr(tokenizer, "convert_tokens_to_ids"):
            for cand in candidates:
                maybe_id = tokenizer.convert_tokens_to_ids(cand)
                if maybe_id is not None:
                    token_ids = [maybe_id]
                    break

        if not token_ids or len(token_ids) != 1:
            raise ValueError(
                f"Answer token {token!r} does not map to exactly one token id. "
                "Use custom answer_tokens that are single-token for your tokenizer."
            )

        ids[token] = int(token_ids[0])
    return ids


def _encode_question(question: str, tokenizer: Any, device: str) -> dict[str, torch.Tensor]:
    if hasattr(tokenizer, "__call__"):
        enc = tokenizer(question, return_tensors="pt")
        if not hasattr(enc, "items"):
            raise TypeError("Tokenizer call must return a mapping with tensor fields.")
        return {k: v.to(device) for k, v in enc.items() if torch.is_tensor(v)}

    if hasattr(tokenizer, "encode"):
        ids = tokenizer.encode(question)
        return {"input_ids": torch.tensor([ids], dtype=torch.long, device=device)}

    raise TypeError("Unsupported tokenizer interface.")


def _forward(question: str, *, output_hidden_states: bool = False, output_attentions: bool = False):
    runtime = get_runtime()
    model = runtime.model
    model.eval()

    inputs = _encode_question(question, runtime.tokenizer, runtime.device)
    with torch.no_grad():
        outputs = model(
            **inputs,
            output_hidden_states=output_hidden_states,
            output_attentions=output_attentions,
            return_dict=True,
        )
    return outputs


def _resolve_hidden_state_layer(hidden_states: tuple[torch.Tensor, ...], layer: int) -> torch.Tensor:
    # HF decoder models usually return: [embeddings, layer1, layer2, ...]
    if layer < 0:
        idx = layer
    elif len(hidden_states) >= 2:
        idx = layer + 1 if layer + 1 < len(hidden_states) else len(hidden_states) - 1
    else:
        idx = min(layer, len(hidden_states) - 1)
    return hidden_states[idx]


def get_activations(question: str, layers: list[int]) -> dict[int, torch.Tensor]:
    """Return residual activations at final token for each requested layer."""
    outputs = _forward(question, output_hidden_states=True)
    hidden_states = outputs.hidden_states
    if hidden_states is None:
        raise RuntimeError("Model did not return hidden states. Ensure output_hidden_states is supported.")

    result: dict[int, torch.Tensor] = {}
    for layer in layers:
        h = _resolve_hidden_state_layer(hidden_states, layer)
        result[layer] = h[0, -1].detach().float().cpu()
    return result


def get_logits(question: str) -> dict[str, float]:
    """Return answer-token logits at the final position."""
    runtime = get_runtime()
    outputs = _forward(question)
    logits = outputs.logits[0, -1].detach().float().cpu()

    return {
        tok: float(logits[token_id].item())
        for tok, token_id in runtime.answer_token_ids.items()
    }


def get_attention_patterns(question: str, layer: int) -> torch.Tensor:
    """Return attention matrix [heads, seq, seq] for a specific layer."""
    outputs = _forward(question, output_attentions=True)
    attentions = outputs.attentions
    if attentions is None:
        raise RuntimeError("Model did not return attentions. Ensure output_attentions is supported.")
    return attentions[layer][0].detach().float().cpu()


def get_sae_features(question: str, layer: int) -> dict[int, float]:
    """Return sparse features for the layer.

    If a custom SAE getter was provided at configure_runtime time, this uses it.
    Otherwise it returns a simple sparse top-k proxy from raw activations.
    """
    runtime = get_runtime()
    if runtime.sae_getter is not None:
        return runtime.sae_getter(question, layer)

    # Simple fallback proxy: top-k absolute activation dimensions.
    vec = get_activations(question, [layer])[layer]
    k = min(64, vec.numel())
    values, indices = torch.topk(vec.abs(), k=k)
    signed_values = vec[indices]
    return {int(i.item()): float(v.item()) for i, v in zip(indices, signed_values)}


def _stack_activations(
    activations: dict[int, torch.Tensor] | list[dict[int, torch.Tensor]],
) -> dict[int, torch.Tensor]:
    # Case 1: already layer -> [N, D]
    if isinstance(activations, dict):
        out: dict[int, torch.Tensor] = {}
        for layer, x in activations.items():
            x = torch.as_tensor(x, dtype=torch.float32)
            if x.ndim == 1:
                x = x.unsqueeze(0)
            if x.ndim != 2:
                raise ValueError(f"Layer {layer} activations must be shape [N, D] or [D].")
            out[int(layer)] = x
        return out

    # Case 2: list of per-example dicts
    if isinstance(activations, list):
        if not activations:
            raise ValueError("Activations list is empty.")
        per_layer: dict[int, list[torch.Tensor]] = {}
        for row in activations:
            for layer, x in row.items():
                per_layer.setdefault(int(layer), []).append(torch.as_tensor(x, dtype=torch.float32))
        return {layer: torch.stack(vs, dim=0) for layer, vs in per_layer.items()}

    raise TypeError("activations must be dict[layer -> tensor] or list[dict[layer -> tensor]].")


def _auc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """Mann-Whitney U based AUC."""
    labels = labels.bool()
    pos = labels.sum().item()
    neg = (~labels).sum().item()
    if pos == 0 or neg == 0:
        return 0.5

    order = torch.argsort(scores)
    sorted_labels = labels[order]
    ranks = torch.arange(1, scores.numel() + 1, dtype=torch.float32)
    rank_sum_pos = ranks[sorted_labels].sum().item()
    u = rank_sum_pos - pos * (pos + 1) / 2
    return float(u / (pos * neg))


def train_probe(
    activations: dict[int, torch.Tensor] | list[dict[int, torch.Tensor]],
    labels: list[bool] | torch.Tensor,
) -> ProbeBundle:
    """Train a difference-of-means logistic probe for each layer.

    Returns ProbeBundle with per-layer AUC and best layer.
    """
    x_by_layer = _stack_activations(activations)
    y = torch.as_tensor(labels, dtype=torch.bool)

    if y.ndim != 1:
        raise ValueError("labels must be a 1D list/tensor of booleans.")
    if y.numel() < 2:
        raise ValueError("Need at least 2 samples to train a probe.")

    weights: dict[int, torch.Tensor] = {}
    biases: dict[int, float] = {}
    auc_by_layer: dict[int, float] = {}

    for layer, x in x_by_layer.items():
        if x.shape[0] != y.numel():
            raise ValueError(
                f"Layer {layer} has {x.shape[0]} samples but labels has {y.numel()}."
            )

        pos_x = x[y]
        neg_x = x[~y]
        if pos_x.numel() == 0 or neg_x.numel() == 0:
            w = torch.zeros(x.shape[1], dtype=torch.float32)
            b = 0.0
            auc = 0.5
        else:
            mu_pos = pos_x.mean(dim=0)
            mu_neg = neg_x.mean(dim=0)
            w = mu_pos - mu_neg

            # Midpoint threshold. Then normalize by score std for better sigmoid scale.
            b = -0.5 * float(torch.dot(mu_pos + mu_neg, w).item())
            scores = x @ w + b
            std = float(scores.std(unbiased=False).item())
            if std > 1e-6:
                w = w / std
                b = b / std
                scores = scores / std
            auc = _auc(scores, y)

        weights[layer] = w.detach().cpu()
        biases[layer] = float(b)
        auc_by_layer[layer] = float(auc)

    best_layer = max(auc_by_layer, key=auc_by_layer.get)
    return ProbeBundle(weights=weights, biases=biases, auc_by_layer=auc_by_layer, best_layer=best_layer)


def apply_probe(
    probe: ProbeBundle,
    activations: dict[int, torch.Tensor] | torch.Tensor,
) -> float:
    """Return P(correct) from probe for one sample."""
    if isinstance(activations, torch.Tensor):
        if probe.best_layer not in probe.weights:
            raise ValueError("Best layer not present in probe weights.")
        vec = activations.float().cpu()
        logit = float(torch.dot(probe.weights[probe.best_layer], vec).item() + probe.biases[probe.best_layer])
        return float(torch.sigmoid(torch.tensor(logit)).item())

    probs = []
    for layer, vec in activations.items():
        if layer not in probe.weights:
            continue
        v = torch.as_tensor(vec, dtype=torch.float32).cpu()
        logit = float(torch.dot(probe.weights[layer], v).item() + probe.biases[layer])
        probs.append(float(torch.sigmoid(torch.tensor(logit)).item()))

    if not probs:
        raise ValueError("No overlapping layers between activations and probe.")

    if probe.best_layer in activations:
        best_vec = torch.as_tensor(activations[probe.best_layer], dtype=torch.float32).cpu()
        best_logit = float(torch.dot(probe.weights[probe.best_layer], best_vec).item() + probe.biases[probe.best_layer])
        return float(torch.sigmoid(torch.tensor(best_logit)).item())

    return float(sum(probs) / len(probs))


def collect_training_activations(
    examples: list[dict[str, Any]],
    layers: list[int],
    question_key: str = "question",
    label_key: str = "is_correct",
) -> tuple[dict[int, torch.Tensor], torch.Tensor]:
    """Helper to build layer matrices from a labeled dataset.

    Each example should have keys like:
    - question (str)
    - is_correct (bool)
    """
    all_rows: list[dict[int, torch.Tensor]] = []
    labels: list[bool] = []

    for ex in examples:
        q = str(ex[question_key])
        y = bool(ex[label_key])
        all_rows.append(get_activations(q, layers))
        labels.append(y)

    x_by_layer = _stack_activations(all_rows)
    y = torch.as_tensor(labels, dtype=torch.bool)
    return x_by_layer, y


def predict_label(prob_correct: float, threshold: float = 0.5) -> str:
    return "CORRECT" if prob_correct >= threshold else "INCORRECT"
