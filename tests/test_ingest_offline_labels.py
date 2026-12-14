import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from ingest_offline_labels import validate_refinements


def valid_candidate(**overrides):
    row = {
        "candidate_id": "candidate-1", "profit": 3.0, "max_drawdown": 1.0,
        "strategy_spec_hash": "sha256:strategy", "attribution": {"entry": "custom"},
        "provenance": {"completed_candles_only": True, "next_candle_execution": True,
                        "source_report_hash": "sha256:report", "candle_data_hash": "fnv1a64:candles"},
        "reward_metadata": {"objective": "profit_minus_lambda_max_drawdown", "lambda": 1.0,
                            "profit": 3.0, "max_drawdown": 1.0, "reward": 2.0},
    }
    row.update(overrides)
    return row


def write(path, value):
    path.write_text(json.dumps(value))


def test_rejects_malformed_refinement(tmp_path):
    source = tmp_path / "refinements.json"
    write(source, {"not": "a refinement"})
    with pytest.raises(ValueError, match="missing_candidate_id"):
        validate_refinements(source)


def test_rejects_duplicate_candidates(tmp_path):
    source = tmp_path / "refinements.json"
    write(source, [valid_candidate(), valid_candidate()])
    with pytest.raises(ValueError, match="duplicate candidate_id"):
        validate_refinements(source)


def test_accepts_strict_refinement_jsonl(tmp_path):
    source = tmp_path / "refinements.jsonl"
    source.write_text(json.dumps(valid_candidate()) + "\n")
    assert validate_refinements(source) == 1
