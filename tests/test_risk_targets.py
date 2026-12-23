import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from prepare_risk_targets import prepare


def write(path, rows):
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")


def test_reward_preserves_profitable_candidates_and_prioritizes_drawdown(tmp_path):
    source = tmp_path / "refined.jsonl"
    output = tmp_path / "targets.jsonl"
    write(source, [
        {"candidate_id": "high-profit", "profit": 10, "max_drawdown": 9},
        {"candidate_id": "low-dd", "profit": 8, "max_drawdown": 1},
        {"candidate_id": "loss", "profit": -1, "max_drawdown": 0.5},
    ])
    manifest = prepare(source, output, 0.5)
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert manifest["preserved_all_candidates"] is True
    assert len(rows) == 3
    by_id = {row["candidate_id"]: row for row in rows}
    assert by_id["high-profit"]["risk_target"]["reward"] == 5.5
    assert by_id["low-dd"]["risk_target"]["reward"] == 7.5
    assert by_id["low-dd"]["risk_target"]["rank"] == 1
    assert by_id["loss"]["risk_target"]["profitable"] is False


def test_nested_outcomes_and_determinism(tmp_path):
    source = tmp_path / "refined.json"
    a = tmp_path / "a.jsonl"
    b = tmp_path / "b.jsonl"
    source.write_text(json.dumps([{
        "id": "x", "outcome": {"profit": 3.0, "max_drawdown": 2.0}
    }]))
    prepare(source, a, 0.25)
    prepare(source, b, 0.25)
    assert a.read_bytes() == b.read_bytes()
    row = json.loads(a.read_text())
    assert row["profit"] == 3.0
    assert row["max_drawdown"] == 2.0
    assert row["objective_metadata"]["reward"] == 2.5


def test_missing_or_negative_drawdown_fails_closed(tmp_path):
    source = tmp_path / "refined.jsonl"
    output = tmp_path / "targets.jsonl"
    write(source, [{"candidate_id": "bad", "profit": 1, "max_drawdown": -1}])
    try:
        prepare(source, output)
    except ValueError as error:
        assert "nonnegative" in str(error)
    else:
        raise AssertionError("invalid drawdown was accepted")
