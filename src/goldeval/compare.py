"""Per-candidate regression gate.

Pooled concordance is printed and is not a gate. A change that helps one
candidate and hurts another still fails.
"""

from __future__ import annotations

from dataclasses import dataclass

from goldeval.errors import GoldsetError
from goldeval.metrics import concordance

DEFAULT_MAX_CONCORDANCE_DROP = 0.03
DEFAULT_MAX_N_IN_TOP20 = 0


@dataclass
class CandidateComparison:
    candidate_id: str
    n: int
    baseline_concordance: float | None
    new_concordance: float | None
    delta: float | None
    n_in_top20: int
    concordance_regression: bool
    n_regression: bool

    @property
    def failed(self) -> bool:
        return self.concordance_regression or self.n_regression


@dataclass
class Comparison:
    baseline_label: str
    new_label: str
    max_concordance_drop: float
    max_n_in_top20: int
    candidates: list[CandidateComparison]
    pooled_baseline: float | None
    pooled_new: float | None

    @property
    def failed(self) -> bool:
        return any(row.failed for row in self.candidates)


def _by_candidate(records: list[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for record in records:
        grouped.setdefault(record["candidate_id"], []).append(record)
    return grouped


def _n_at_20(rows: list[dict]) -> int:
    ordered = sorted(rows, key=lambda row: (-row["score"], row["pair_id"]))
    window = ordered[: min(20, len(ordered))]
    return sum(1 for row in window if row["gold_grade"] == "N")


def _pair_key(rows: list[dict]) -> tuple[str, ...]:
    return tuple(sorted(row["pair_id"] for row in rows))


def compare_records(
    baseline: list[dict],
    new: list[dict],
    *,
    baseline_label: str,
    new_label: str,
    max_concordance_drop: float = DEFAULT_MAX_CONCORDANCE_DROP,
    max_n_in_top20: int = DEFAULT_MAX_N_IN_TOP20,
) -> Comparison:
    base_groups = _by_candidate(baseline)
    new_groups = _by_candidate(new)
    if set(base_groups) != set(new_groups):
        raise GoldsetError("the two runs do not cover the same candidates")
    rows: list[CandidateComparison] = []
    for candidate_id in sorted(base_groups):
        left = base_groups[candidate_id]
        right = new_groups[candidate_id]
        if _pair_key(left) != _pair_key(right):
            raise GoldsetError(f"{candidate_id}: the two runs do not cover the same pairs")
        by_id = {row["pair_id"]: row for row in right}
        for row in left:
            other = by_id[row["pair_id"]]
            if other["gold_grade"] != row["gold_grade"]:
                raise GoldsetError(
                    f"{row['pair_id']}: gold grades differ; "
                    "this is a label change, not a scorer change"
                )
        base_c = concordance(left)
        new_c = concordance(right)
        if base_c is None or new_c is None:
            raise GoldsetError(
                f"{candidate_id}: concordance is undefined (no gold-differing pairs)"
            )
        drop = base_c - new_c
        n20 = _n_at_20(right)
        rows.append(
            CandidateComparison(
                candidate_id=candidate_id,
                n=len(right),
                baseline_concordance=base_c,
                new_concordance=new_c,
                delta=new_c - base_c,
                n_in_top20=n20,
                concordance_regression=drop > max_concordance_drop + 1e-12,
                n_regression=n20 > max_n_in_top20,
            )
        )
    return Comparison(
        baseline_label=baseline_label,
        new_label=new_label,
        max_concordance_drop=max_concordance_drop,
        max_n_in_top20=max_n_in_top20,
        candidates=rows,
        pooled_baseline=concordance(baseline),
        pooled_new=concordance(new),
    )


def format_comparison(result: Comparison) -> str:
    lines = [
        (
            "gate: each candidate's full slate. "
            "The last row pools within-candidate pairs and is not a gate."
        ),
        (
            f"fail if concordance drops more than {result.max_concordance_drop:.3f} "
            f"or gold N in that candidate's top-20 is above {result.max_n_in_top20}"
        ),
        f"baseline: {result.baseline_label}",
        f"new:      {result.new_label}",
        "",
        f"{'candidate':<16}{'n':>4}{'base':>10}{'new':>10}{'delta':>10}{'N@20':>7}  result",
    ]
    for row in result.candidates:
        base = _fmt(row.baseline_concordance)
        new = _fmt(row.new_concordance)
        delta = _fmt_signed(row.delta)
        reasons = []
        if row.concordance_regression:
            reasons.append("concordance drop")
        if row.n_regression:
            reasons.append("N in top-20")
        status = "ok" if not reasons else "REGRESSION " + ", ".join(reasons)
        lines.append(
            f"{row.candidate_id:<16}{row.n:>4}{base:>10}{new:>10}"
            f"{delta:>10}{row.n_in_top20:>7}  {status}"
        )
    pooled_delta = None
    if result.pooled_baseline is not None and result.pooled_new is not None:
        pooled_delta = result.pooled_new - result.pooled_baseline
    lines.append(
        f"{'all pairs':<16}{'':>4}{_fmt(result.pooled_baseline):>10}{_fmt(result.pooled_new):>10}"
        f"{_fmt_signed(pooled_delta):>10}{'':>7}  not a gate"
    )
    lines.append("")
    lines.append("result: regression" if result.failed else "result: ok")
    return "\n".join(lines) + "\n"


def _fmt(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.3f}"


def _fmt_signed(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:+.3f}"
