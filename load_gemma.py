"""Quick Gemma load smoke-test.

Usage:
  uv run load_gemma.py --model google/gemma-2-2b --prompt "2+2=?\nA.3\nB.4\nC.5\nD.6\nAnswer:"
"""

from __future__ import annotations

import argparse
import torch

from tools import configure_runtime, get_logits, load_gemma


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="google/gemma-2-2b")
    parser.add_argument("--prompt", default="What is 2+2?\n\nA. 3\nB. 4\nC. 5\nD. 6\n\nAnswer:")
    args = parser.parse_args()

    model, tokenizer, device = load_gemma(args.model)
    configure_runtime(model, tokenizer, device=device)

    logits = get_logits(args.prompt)
    pred = max(logits, key=logits.get)

    print(f"device: {device}")
    print(f"predicted_letter: {pred}")
    for k, v in logits.items():
        print(f"{k}: {v:.4f}")


if __name__ == "__main__":
    with torch.no_grad():
        main()
