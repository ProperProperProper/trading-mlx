import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from ingest_custom_refinement import ingest


def candidate(**overrides):
    row = {
        "candidate_id": "custom-1", "profit": 12.0, "max_drawdown": 3.0,
        "strategy_spec_hash": "sha256:strategy", "attribution": {"entry": "custom", "exit": "custom"},
        "provenance": {"completed_candles_only": True, "next_candle_execution": True, "source_report_hash": "sha256:report", "candle_data_hash": "fnv1a64:candles"},
        "reward_metadata": {"objective": "profit_minus_lambda_max_drawdown", "lambda": 0.5, "profit": 12.0, "max_drawdown": 3.0, "reward": 10.5},
    }
    row.update(overrides)
    return row


def test_ingests_sorted_deterministic_risk_targets(tmp_path):
    source, output = tmp_path / "candidates.json", tmp_path / "ingested.jsonl"
    source.write_text(json.dumps({"candidates": [candidate(), candidate(candidate_id="custom-2", profit=11.0, max_drawdown=1.0, reward_metadata={"objective": "profit_minus_lambda_max_drawdown", "lambda": .5, "profit": 11.0, "max_drawdown": 1.0, "reward": 10.5})]}))
    manifest = ingest(source, output, .5)
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert manifest["count"] == 2
    assert [row["candidate_id"] for row in rows] == ["custom-1", "custom-2"]
    assert rows[0]["schema"] == "trading-mlx.custom-refinement.v1"


def test_rejects_noncausal_or_unprofitable_candidate(tmp_path):
    source, output = tmp_path / "bad.jsonl", tmp_path / "out.jsonl"
    bad = candidate(profit=0)
    source.write_text(json.dumps(bad) + "\n")
    try: ingest(source, output, .5)
    except ValueError as error: assert "not_profitable" in str(error)
    else: raise AssertionError("unprofitable candidate accepted")
    bad = candidate(provenance={"completed_candles_only": False})
    source.write_text(json.dumps(bad) + "\n")
    try: ingest(source, output, .5)
    except ValueError as error: assert "causal" in str(error)
    else: raise AssertionError("noncausal candidate accepted")


def test_rejects_tampered_reward_metadata(tmp_path):
    source, output = tmp_path / "bad.jsonl", tmp_path / "out.jsonl"
    row = candidate(); row["reward_metadata"]["reward"] = 999
    source.write_text(json.dumps(row) + "\n")
    try: ingest(source, output, .5)
    except ValueError as error: assert "deterministic_reward" in str(error)
    else: raise AssertionError("tampered reward accepted")
