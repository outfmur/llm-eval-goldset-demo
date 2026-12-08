from pathlib import Path

from goldeval.cli import main

ROOT = Path(__file__).resolve().parents[1]


def test_run_report_and_compare_round_trip(tmp_path):
    out = tmp_path / "v2.json"
    code = main(
        [
            "run",
            "--gold",
            str(ROOT / "data" / "goldset.jsonl"),
            "--candidates",
            str(ROOT / "data" / "candidates.jsonl"),
            "--jobs",
            str(ROOT / "data" / "jobs.jsonl"),
            "--prompt",
            str(ROOT / "prompts" / "v2.txt"),
            "--out",
            str(out),
        ]
    )
    assert code == 0
    assert out.with_suffix(".predictions.jsonl").is_file()
    report = tmp_path / "report.md"
    html = tmp_path / "report.html"
    assert main(["report", str(out), "--out", str(report)]) == 0
    assert main(["report", str(out), "--format", "html", "--out", str(html)]) == 0
    text = report.read_text(encoding="utf-8")
    assert "c-sales" in text
    assert "kappa" in text
    assert "Synthetic fixture" in text
    page = html.read_text(encoding="utf-8")
    assert "<table>" in page and "Synthetic fixture" in page
    assert main(["compare", str(out), str(out), "--max-concordance-drop", "0"]) == 0


def test_missing_gold_on_jsonl_is_a_usage_error(tmp_path):
    path = tmp_path / "preds.jsonl"
    path.write_text("{}\n", encoding="utf-8")
    assert main(["report", str(path)]) == 2
