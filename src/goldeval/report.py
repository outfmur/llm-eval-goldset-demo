"""Markdown and HTML reports recomputed from the records in a run."""

from __future__ import annotations

import html

from goldeval import __version__
from goldeval.metrics import MetricReport, SliceMetrics, evaluate
from goldeval.rubric import GRADES

_BANNER = (
    "Synthetic fixture. People, employers, and postings are invented. "
    "Figures describe this run only."
)


def metric_rows(run: dict) -> list[dict]:
    rows = []
    for record in run["records"]:
        rows.append(
            {
                "pair_id": record["pair_id"],
                "candidate_id": record["candidate_id"],
                "job_id": record["job_id"],
                "split": record["split"],
                "gold_grade": record["gold_grade"],
                "gold_score": record.get("gold_score"),
                "evaluated_grade": record["evaluated_grade"],
                "score": record["score"],
                "reason": record.get("reason"),
                "job_title": record.get("job_title"),
                "candidate_name": record.get("candidate_name"),
                "grader_a": record.get("grader_a"),
                "grader_b": record.get("grader_b"),
            }
        )
    return rows


def render(run: dict, fmt: str, *, top: int = 8) -> str:
    report = evaluate(metric_rows(run), grade_source=run.get("grade_source", "model"))
    report.disagreements = report.disagreements[:top]
    if fmt == "html":
        return _html_document(run, report)
    if fmt == "md":
        return _markdown(run, report)
    raise ValueError(f"unknown format {fmt}")


def _num(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def _markdown(run: dict, report: MetricReport) -> str:
    pooled = report.pooled
    lines = [
        f"# goldeval report · {run.get('prompt_version', '')}",
        "",
        f"> {_BANNER}",
        "",
        f"- Scorer: `{run.get('scorer')}` · model `{run.get('model_version')}`",
        f"- Prompt: `{run.get('prompt_path')}` ({run.get('prompt_version')})",
        f"- Pairs: {pooled.n} · grade source: {report.grade_source}",
        f"- Created: {run.get('created_at')}",
        "",
        "## Pooled",
        "",
        _slice_table_md(pooled),
        "",
        "### Per class",
        "",
        _class_table_md(pooled),
        "",
        "### Confusion (rows are gold, columns are the evaluated grade)",
        "",
        _confusion_md(pooled),
        "",
        "## Per candidate",
        "",
        "The regression gate reads this table, not the pooled row. "
        "Top-20 counts gold grade N inside the candidate's own ranking.",
        "",
        _candidate_table_md(report),
        "",
        "Good means H or M. good@K is the share of the top K that is good. "
        "cap@K is the share of that candidate's good jobs captured in the top K. "
        "N@K counts gold grade N in the top K.",
        "",
        _list_table_md(report),
        "",
        "## Dev and holdout",
        "",
        "Holdout employers do not appear in dev. Score cutpoints, when used, "
        "are fit on dev only. Top-20 is not reported on a split: a holdout slate "
        "is too short for that list.",
        "",
        _split_table_md(report),
        "",
        "## Graders",
        "",
        f"Quadratic weighted kappa, grader vs grader: {_num(report.grader_kappa)}.",
        "",
        "## Noise floor",
        "",
        _noise_md(run.get("noise_floor")),
        "",
        "## Score cutpoints",
        "",
        _thresholds_md(run.get("grade_thresholds")),
        "",
        "## Where the evaluated grade misses the gold grade",
        "",
    ]
    if not report.disagreements:
        lines.append("No grade misses.")
    else:
        for row in report.disagreements:
            title = row.get("job_title") or row["job_id"]
            name = row.get("candidate_name") or row["candidate_id"]
            lines.append(
                f"- `{row['pair_id']}` {name} · {title}: "
                f"gold {row['gold_grade']}, evaluated {row['evaluated_grade']}, "
                f"score {row['score']}. {row.get('reason') or ''}"
            )
    lines.extend(["", f"_goldeval {__version__}_", ""])
    return "\n".join(lines)


def _slice_table_md(metrics: SliceMetrics) -> str:
    header = (
        "| accuracy | macro F1 | kappa (quadratic) | concordance | spearman | calibration MAE |"
    )
    sep = "| --- | --- | --- | --- | --- | --- |"
    row = (
        f"| {_num(metrics.accuracy)} | {_num(metrics.macro_f1)} | "
        f"{_num(metrics.kappa_quadratic)} | {_num(metrics.concordance)} | "
        f"{_num(metrics.spearman)} | {_num(metrics.calibration_mae, 2)} |"
    )
    return "\n".join([header, sep, row])


def _class_table_md(metrics: SliceMetrics) -> str:
    lines = ["| grade | precision | recall | F1 | support |", "| --- | --- | --- | --- | --- |"]
    for row in metrics.per_class:
        lines.append(
            f"| {row.label} | {_num(row.precision)} | {_num(row.recall)} | "
            f"{_num(row.f1)} | {row.support} |"
        )
    return "\n".join(lines)


def _confusion_md(metrics: SliceMetrics) -> str:
    labels = list(GRADES)
    header = "| gold \\\\ pred | " + " | ".join(labels) + " |"
    sep = "| --- | " + " | ".join("---" for _ in labels) + " |"
    lines = [header, sep]
    for label, row in zip(labels, metrics.confusion, strict=True):
        lines.append(f"| {label} | " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def _candidate_table_md(report: MetricReport) -> str:
    lines = [
        "| candidate | n | accuracy | kappa | concordance | spearman | good@10 | cap@10 | N@20 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in report.per_candidate:
        metrics = row.overall
        at_10 = next(item for item in metrics.at_k if item.k == 10)
        at_20 = next(item for item in metrics.at_k if item.k == 20)
        lines.append(
            f"| {row.candidate_id} | {metrics.n} | {_num(metrics.accuracy)} | "
            f"{_num(metrics.kappa_quadratic)} | {_num(metrics.concordance)} | "
            f"{_num(metrics.spearman)} | {_num(at_10.good_share)} | "
            f"{_num(at_10.good_capture)} | {at_20.n_count} |"
        )
    return "\n".join(lines)


def _list_table_md(report: MetricReport) -> str:
    lines = [
        "| candidate | good@5 | cap@5 | N@5 | good@10 | cap@10 | N@10 | good@20 | cap@20 | N@20 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in report.per_candidate:
        cells = [row.candidate_id]
        for item in row.overall.at_k:
            cells.append(_num(item.good_share))
            cells.append(_num(item.good_capture))
            cells.append(str(item.n_count))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _split_table_md(report: MetricReport) -> str:
    lines = [
        "| split | n | accuracy | kappa | concordance | spearman |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for name, metrics in (("dev", report.dev), ("holdout", report.holdout)):
        lines.append(
            f"| {name} | {metrics.n} | {_num(metrics.accuracy)} | "
            f"{_num(metrics.kappa_quadratic)} | {_num(metrics.concordance)} | "
            f"{_num(metrics.spearman)} |"
        )
    return "\n".join(lines)


def _noise_md(noise: dict | None) -> str:
    if not noise:
        return "Not measured (this artifact was imported, not scored twice)."
    grade = _num(noise.get("grade_agreement"))
    return (
        f"Two passes on the same inputs. Grade agreement {grade}. "
        f"Score MAE {_num(noise.get('score_mae'), 2)}. "
        f"Exact score agreement {_num(noise.get('score_exact_agreement'))}."
    )


def _thresholds_md(thresholds: dict | None) -> str:
    if not thresholds:
        return "The scorer emitted a grade for every pair. No cutpoints were fit."
    return (
        f"Fit on `{thresholds['fit_split']}` only, grid step {thresholds['grid_step']}. "
        f"score ≥ {thresholds['cH']} → H, ≥ {thresholds['cM']} → M, "
        f"≥ {thresholds['cL']} → L, else N. "
        f"Dev kappa {_num(thresholds.get('dev_kappa'))}."
    )


def _html_document(run: dict, report: MetricReport) -> str:
    pooled = report.pooled
    cards = "".join(
        f"<div class='card'><div class='k'>{html.escape(label)}</div>"
        f"<div class='v'>{html.escape(_num(value))}</div></div>"
        for label, value in (
            ("Accuracy", pooled.accuracy),
            ("Quadratic kappa", pooled.kappa_quadratic),
            ("Concordance", pooled.concordance),
            ("Spearman", pooled.spearman),
        )
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>goldeval report</title>
<style>
  body {{ margin: 0; background: #f4f1ea; color: #1c1917;
         font: 15px/1.5 "Iowan Old Style", Palatino, Georgia, serif; }}
  main {{ max-width: 920px; margin: 0 auto; padding: 32px 20px 64px; }}
  h1 {{ font-weight: 600; letter-spacing: -0.02em; margin-bottom: 0.2em; }}
  h2 {{ font-size: 1.15rem; margin-top: 2em; }}
  .banner {{ background: #fff; border: 1px solid #e7e5e4; padding: 10px 14px; }}
  .meta {{ color: #44403c; }}
  .cards {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; }}
  .card {{ background: #fff; border: 1px solid #e7e5e4; padding: 10px 12px; }}
  .k {{ font: 12px/1.3 ui-sans-serif, system-ui, sans-serif; color: #57534e;
        text-transform: uppercase; letter-spacing: 0.04em; }}
  .v {{ font-size: 1.4rem; }}
  table {{ border-collapse: collapse; width: 100%; background: #fff; }}
  th, td {{ border-bottom: 1px solid #e7e5e4; text-align: right; padding: 6px 8px;
           font: 13px/1.4 ui-sans-serif, system-ui, sans-serif; }}
  th:first-child, td:first-child {{ text-align: left; }}
  th {{ color: #44403c; font-weight: 600; }}
  .diag {{ background: #e7f0ea; }}
  ul {{ padding-left: 1.1em; }}
  footer {{ margin-top: 2em; color: #57534e; font-size: 0.9rem; }}
</style>
</head>
<body>
<main>
  <h1>Interview-likelihood gold set</h1>
  <p class="banner">{html.escape(_BANNER)}</p>
  <p class="meta">Scorer {html.escape(str(run.get("scorer")))}
     · model {html.escape(str(run.get("model_version")))}
     · prompt {html.escape(str(run.get("prompt_version")))}
     · {pooled.n} pairs · grades from {html.escape(report.grade_source)}
     · {html.escape(str(run.get("created_at")))}</p>
  <div class="cards">{cards}</div>
  <h2>Per candidate</h2>
  <p>The gate uses this table. Pooled concordance is not a gate.
     N@20 is the count of gold grade N in that candidate's top 20.</p>
  {_candidate_html(report)}
  <h2>Per class</h2>
  {_class_html(pooled)}
  <h2>Confusion</h2>
  <p>Rows are the gold grade. Columns are the evaluated grade.</p>
  {_confusion_html(pooled)}
  <h2>Dev and holdout</h2>
  <p>Holdout employers are absent from dev. Cutpoints, if any, are fit on dev only.</p>
  {_split_html(report)}
  <h2>Graders and noise</h2>
  <p>Quadratic weighted kappa, grader versus grader: {html.escape(_num(report.grader_kappa))}.</p>
  <p>{html.escape(_noise_md(run.get("noise_floor")))}</p>
  <p>{html.escape(_thresholds_md(run.get("grade_thresholds")))}</p>
  <h2>Grade misses</h2>
  {_miss_html(report)}
  <footer>goldeval {html.escape(__version__)}</footer>
</main>
</body>
</html>
"""


def _candidate_html(report: MetricReport) -> str:
    rows = []
    for row in report.per_candidate:
        metrics = row.overall
        at_10 = next(item for item in metrics.at_k if item.k == 10)
        at_20 = next(item for item in metrics.at_k if item.k == 20)
        rows.append(
            "<tr>"
            f"<td>{html.escape(row.candidate_id)}</td>"
            f"<td>{metrics.n}</td>"
            f"<td>{_num(metrics.accuracy)}</td>"
            f"<td>{_num(metrics.kappa_quadratic)}</td>"
            f"<td>{_num(metrics.concordance)}</td>"
            f"<td>{_num(at_10.good_share)}</td>"
            f"<td>{_num(at_10.good_capture)}</td>"
            f"<td>{at_20.n_count}</td>"
            "</tr>"
        )
    return (
        "<table><thead><tr><th>candidate</th><th>n</th><th>accuracy</th><th>kappa</th>"
        "<th>concordance</th><th>good@10</th><th>capture@10</th><th>N@20</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
    )


def _class_html(metrics: SliceMetrics) -> str:
    rows = []
    for row in metrics.per_class:
        rows.append(
            "<tr>"
            f"<td>{row.label}</td><td>{_num(row.precision)}</td><td>{_num(row.recall)}</td>"
            f"<td>{_num(row.f1)}</td><td>{row.support}</td></tr>"
        )
    return (
        "<table><thead><tr><th>grade</th><th>precision</th><th>recall</th>"
        f"<th>F1</th><th>support</th></tr></thead><tbody>{''.join(rows)}</tbody></table>"
    )


def _confusion_html(metrics: SliceMetrics) -> str:
    labels = list(GRADES)
    head = "".join(f"<th>{label}</th>" for label in labels)
    body = []
    for label, row in zip(labels, metrics.confusion, strict=True):
        cells = []
        for col, value in enumerate(row):
            cls = " class='diag'" if labels[col] == label else ""
            cells.append(f"<td{cls}>{value}</td>")
        body.append(f"<tr><td>{label}</td>{''.join(cells)}</tr>")
    return (
        f"<table><thead><tr><th>gold \\ pred</th>{head}</tr></thead>"
        f"<tbody>{''.join(body)}</tbody></table>"
    )


def _split_html(report: MetricReport) -> str:
    rows = []
    for name, metrics in (("dev", report.dev), ("holdout", report.holdout)):
        rows.append(
            "<tr>"
            f"<td>{name}</td><td>{metrics.n}</td><td>{_num(metrics.accuracy)}</td>"
            f"<td>{_num(metrics.kappa_quadratic)}</td><td>{_num(metrics.concordance)}</td>"
            "</tr>"
        )
    return (
        "<table><thead><tr><th>split</th><th>n</th><th>accuracy</th><th>kappa</th>"
        f"<th>concordance</th></tr></thead><tbody>{''.join(rows)}</tbody></table>"
    )


def _miss_html(report: MetricReport) -> str:
    if not report.disagreements:
        return "<p>No grade misses.</p>"
    items = []
    for row in report.disagreements:
        title = row.get("job_title") or row["job_id"]
        name = row.get("candidate_name") or row["candidate_id"]
        items.append(
            "<li><code>"
            + html.escape(row["pair_id"])
            + "</code> "
            + html.escape(f"{name} · {title}: gold {row['gold_grade']}, ")
            + html.escape(
                f"evaluated {row['evaluated_grade']}, score {row['score']}. "
                f"{row.get('reason') or ''}"
            )
            + "</li>"
        )
    return "<ul>" + "".join(items) + "</ul>"
