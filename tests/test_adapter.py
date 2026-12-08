import json
from pathlib import Path

from goldeval.adapter import load_external, write_jsonl

ROOT = Path(__file__).resolve().parents[1]


def test_example_csv_becomes_prediction_jsonl(tmp_path):
    rows = load_external(ROOT / "examples" / "scores.csv")
    assert len(rows) == 3
    assert rows[0]["predicted_grade"] == "H"
    assert rows[0]["scores"]["score"] == 82
    assert rows[0]["scores"]["required_hit"] == 1.0
    assert rows[2]["predicted_grade"] is None
    out = tmp_path / "preds.jsonl"
    write_jsonl(out, rows)
    again = load_external(out)
    assert again == rows
    first = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
    assert set(first) == {"pair_id", "run", "scores", "predicted_grade"}
