"""Export a flat score table into goldeval prediction JSONL.

    python examples/adapt_scores.py examples/scores.csv -o /tmp/preds.jsonl

The CSV is a format example. It is not a measured run.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from goldeval.adapter import load_external, write_jsonl
from goldeval.errors import GoldsetError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Normalize external scores to prediction JSONL.")
    parser.add_argument("source", type=Path, help="CSV or JSONL export")
    parser.add_argument("-o", "--out", type=Path, required=True, help="prediction JSONL path")
    args = parser.parse_args(argv)
    try:
        rows = load_external(args.source)
        write_jsonl(args.out, rows)
    except GoldsetError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"wrote {len(rows)} predictions to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
