"""Command line: run, compare, report."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from goldeval import __version__
from goldeval.compare import (
    DEFAULT_MAX_CONCORDANCE_DROP,
    DEFAULT_MAX_N_IN_TOP20,
    compare_records,
    format_comparison,
)
from goldeval.errors import GoldsetError
from goldeval.report import render
from goldeval.runner import execute, resolve_run, write_run

_GOLD = Path("data/goldset.jsonl")
_CANDIDATES = Path("data/candidates.jsonl")
_JOBS = Path("data/jobs.jsonl")
_PROMPT = Path("prompts/v2.txt")


def _build() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="goldeval",
        description="Score a hand-labeled interview gold set and gate regressions per candidate.",
    )
    parser.add_argument("--version", action="version", version=f"goldeval {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="score the gold set and write a run JSON file")
    run.add_argument("--gold", type=Path, default=_GOLD)
    run.add_argument("--candidates", type=Path, default=_CANDIDATES)
    run.add_argument("--jobs", type=Path, default=_JOBS)
    run.add_argument("--prompt", type=Path, default=_PROMPT)
    run.add_argument("--scorer", choices=("heuristic", "openai"), default="heuristic")
    run.add_argument("--out", type=Path, required=True, help="run JSON path, usually under runs/")

    compare = sub.add_parser(
        "compare",
        help="gate a new run against a baseline, one row per candidate",
    )
    compare.add_argument("baseline", type=Path)
    compare.add_argument("new", type=Path)
    compare.add_argument(
        "--gold", type=Path, default=None, help="required when a side is CSV or JSONL"
    )
    compare.add_argument("--max-concordance-drop", type=float, default=DEFAULT_MAX_CONCORDANCE_DROP)
    compare.add_argument("--max-n-in-top20", type=int, default=DEFAULT_MAX_N_IN_TOP20)

    report = sub.add_parser("report", help="write a Markdown or HTML report for one run")
    report.add_argument("run", type=Path)
    report.add_argument("--gold", type=Path, default=None)
    report.add_argument("--format", choices=("md", "html"), default="md")
    report.add_argument("--out", type=Path, default=None)
    report.add_argument("--top", type=int, default=8, help="grade misses to list")
    return parser


def _print_run_summary(run: dict) -> None:
    pooled = run["metrics"]["pooled"]
    print(
        f"pairs {pooled['n']}  scorer {run['scorer']}  prompt {run['prompt_version']}  "
        f"grades {run['grade_source']}"
    )
    print(
        "pooled  "
        f"accuracy {_fmt(pooled['accuracy'])}  "
        f"kappa {_fmt(pooled['kappa_quadratic'])}  "
        f"concordance {_fmt(pooled['concordance'])}  "
        f"spearman {_fmt(pooled['spearman'])}"
    )
    noise = run.get("noise_floor") or {}
    if noise:
        print(
            "noise   "
            f"grade agreement {_fmt(noise.get('grade_agreement'))}  "
            f"score MAE {_fmt(noise.get('score_mae'), 2)}"
        )
    print(f"{'candidate':<16}{'conc':>8}{'N@20':>6}{'acc':>8}")
    for row in run["metrics"]["per_candidate"]:
        overall = row["overall"]
        n20 = next(item["n_count"] for item in overall["at_k"] if item["k"] == 20)
        print(
            f"{row['candidate_id']:<16}{_fmt(overall['concordance']):>8}{n20:>6}"
            f"{_fmt(overall['accuracy']):>8}"
        )


def _fmt(value, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}f}"


def main(argv: list[str] | None = None) -> int:
    parser = _build()
    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            run = execute(
                gold_path=args.gold,
                candidate_path=args.candidates,
                job_path=args.jobs,
                prompt_path=args.prompt,
                scorer_name=args.scorer,
            )
            predictions = write_run(args.out, run)
            print(f"wrote {args.out}")
            print(f"wrote {predictions}")
            _print_run_summary(run)
            return 0
        if args.command == "compare":
            baseline = resolve_run(args.baseline, args.gold)
            new = resolve_run(args.new, args.gold)
            result = compare_records(
                baseline["records"],
                new["records"],
                baseline_label=str(args.baseline),
                new_label=str(args.new),
                max_concordance_drop=args.max_concordance_drop,
                max_n_in_top20=args.max_n_in_top20,
            )
            sys.stdout.write(format_comparison(result))
            return 1 if result.failed else 0
        document = render(resolve_run(args.run, args.gold), args.format, top=args.top)
        if args.out is None:
            sys.stdout.write(document)
        else:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(document, encoding="utf-8")
            print(f"wrote {args.out}")
        return 0
    except GoldsetError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
