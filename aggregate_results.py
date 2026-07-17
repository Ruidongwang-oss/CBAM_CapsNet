from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate experiment summary.json files into a CSV table.")
    parser.add_argument("--input", type=Path, required=True, help="Directory containing variant subdirectories.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    records = []
    for summary_path in sorted(args.input.glob("*/summary.json")):
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
        record = {"variant": summary_path.parent.name}
        for metric, values in payload.items():
            record[f"{metric}_mean"] = values["mean"]
            record[f"{metric}_std"] = values["sample_standard_deviation"]
        records.append(record)
    if not records:
        raise FileNotFoundError(f"No */summary.json files found under {args.input}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
