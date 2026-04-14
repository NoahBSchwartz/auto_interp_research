"""Export private labels for a held-out test subset outside repo workspace."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets import load_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="cais/mmlu")
    parser.add_argument("--config", default="all")
    parser.add_argument("--out", required=True, help="Path outside agent workspace, e.g. ~/private_eval/test_labels_300.jsonl")
    parser.add_argument("--num", type=int, default=300)
    args = parser.parse_args()

    ds = load_dataset(args.dataset, args.config)["test"]
    n = min(args.num, len(ds))

    out_path = Path(args.out).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8") as f:
        for i in range(n):
            row = ds[i]
            rec = {
                "id": f"test-{i}",
                "answer": row["answer"],
            }
            f.write(json.dumps(rec) + "\n")

    print(f"Wrote private labels: {out_path} ({n} rows)")


if __name__ == "__main__":
    main()
