import json
import subprocess
import sys
import math
from pathlib import Path

ROOT = Path(__file__).parents[1]
SCRIPT = ROOT / "scripts" / "evaluate_generated_outputs.py"
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_generated_outputs import drawdown_attribution


def write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def decision(action, size=10):
    return {"action": action, "size_pct": size if action != "HOLD" else 0, "stop_loss_pct": 1, "take_profit_pct": 2, "rationale": "offline"}


def run(tmp_path, baseline, refined, model, bars):
    paths = []
    for name, rows in (("baseline", baseline), ("refined", refined), ("model", model), ("bars", bars)):
        path = tmp_path / f"{name}.jsonl"; write(path, rows); paths.append(path)
    return subprocess.run([sys.executable, str(SCRIPT), "--bars", str(paths[3]), "--baseline", str(paths[0]), "--refined", str(paths[1]), "--model", str(paths[2]), "--artifact-dir", str(tmp_path / "evaluation"), "--fee-bps", "1", "--slippage-bps", "1", "--funding-bps", "0"], capture_output=True, text=True)


def test_metrics_and_comparison_are_written(tmp_path):
    bars = [{"entry": 100, "exit": 110}, {"entry": 100, "exit": 90}, {"entry": 100, "exit": 100}]
    result = run(tmp_path, [decision("LONG"), decision("SHORT"), decision("HOLD")], [decision("LONG"), decision("LONG"), decision("HOLD")], [decision("LONG"), decision("LONG"), decision("HOLD")], bars)
    assert result.returncode == 0, result.stderr
    metrics = json.loads((tmp_path / "evaluation" / "metrics.json").read_text())
    assert {"total_return", "max_drawdown", "sharpe", "win_rate", "profit_factor"} <= set(metrics["model"])
    comparison = json.loads((tmp_path / "evaluation" / "comparison.json").read_text())
    assert "model" in comparison and "total_return" in comparison["model"]
    assert json.loads((tmp_path / "evaluation" / "manifest.json").read_text())["offline_only"] is True


def test_rejects_malformed_output(tmp_path):
    result = run(tmp_path, [decision("LONG")], [{"bad": True}], [decision("LONG")], [{"entry": 100, "exit": 101}])
    assert result.returncode != 0
    assert "schema" in (result.stderr + result.stdout).lower()


def test_rejects_mismatched_rows_and_forbidden_content(tmp_path):
    result = run(tmp_path, [decision("LONG")], [decision("LONG"), decision("HOLD")], [decision("LONG")], [{"entry": 100, "exit": 101}])
    assert result.returncode != 0
    result = run(tmp_path, [decision("LONG")], [decision("LONG")], [{**decision("LONG"), "rationale": "live order"}], [{"entry": 100, "exit": 101}])
    assert result.returncode != 0


def test_zero_loss_profit_factor_is_reported_as_inf(tmp_path):
    result = run(tmp_path, [decision("HOLD")], [decision("LONG")], [decision("LONG")], [{"entry": 100, "exit": 110}])
    assert result.returncode == 0, result.stderr
    metrics = json.loads((tmp_path / "evaluation" / "metrics.json").read_text())
    assert metrics["model"]["profit_factor"] == "inf"

def test_drawdown_attribution_reports_explicit_entry_exit_components():
    result = drawdown_attribution([
        {"drawdown_attribution": {"entry": 0.10, "exit": 0.30}},
        {"drawdown_attribution": {"entry": 0.20, "exit": 0.10}},
    ])
    assert result["supported"] is True
    assert math.isclose(result["entry"]["total"], 0.30)
    assert math.isclose(result["exit"]["total"], 0.40)

def test_drawdown_attribution_is_unsupported_without_explicit_components():
    assert drawdown_attribution([{"net_return": -0.1}])["supported"] is False

def test_replay_metrics_include_entry_exit_attribution(tmp_path):
    bars = [{"entry": 100, "exit": 90, "drawdown_attribution": {"entry": 0.25, "exit": 0.75}}]
    result = run(tmp_path, [decision("LONG")], [decision("LONG")], [decision("LONG")], bars)
    assert result.returncode == 0, result.stderr
    metrics = json.loads((tmp_path / "evaluation" / "metrics.json").read_text())
    attribution = metrics["model"]["drawdown_attribution"]
    assert attribution["supported"] is True
    assert attribution["entry"]["share"] == 0.25
