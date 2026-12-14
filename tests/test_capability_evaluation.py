import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
SCRIPT = ROOT / "scripts" / "evaluate_capabilities.py"


def write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def output(key_row, action):
    return dict(key_row, action=action, size_pct=10 if action != "HOLD" else 0, stop_loss_pct=1, take_profit_pct=2, rationale="offline")


def test_capability_metrics_and_dd_attribution(tmp_path):
    keys = [{"decision_ts": i, "symbol": "BTCUSDT", "venue": "BYBIT", "timeframe": "4m"} for i in range(3)]
    labels = [dict(row, label={"action": action}) for row, action in zip(keys, ("LONG", "SHORT", "HOLD"))]
    canonical = [dict(row, regime="Trend", canonical_action=action) for row, action in zip(keys, ("LONG", "SHORT", "HOLD"))]
    metadata = [dict(row, trade_outcome={"return_pct": value}) for row, value in zip(keys, (2, -1, 0))]
    paths = {}
    for name, rows in (("labels", labels), ("canonical", canonical), ("metadata", metadata), ("model", [output(row, action) for row, action in zip(keys, ("LONG", "SHORT", "HOLD"))]), ("baseline", [output(row, "HOLD") for row in keys]), ("refined", [output(row, action) for row, action in zip(keys, ("LONG", "LONG", "HOLD"))])):
        paths[name] = tmp_path / f"{name}.jsonl"; write(paths[name], rows)
    artifact = tmp_path / "evaluation"
    result = subprocess.run([sys.executable, str(SCRIPT), "--model-output", str(paths["model"]), "--baseline-output", str(paths["baseline"]), "--refined-output", str(paths["refined"]), "--canonical-jepa", str(paths["canonical"]), "--strategy-labels", str(paths["labels"]), "--metadata", str(paths["metadata"]), "--artifact-dir", str(artifact)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    metrics = json.loads((artifact / "capability_metrics.json").read_text())
    assert metrics["model"]["strategy_label_agreement"] == 1.0
    assert metrics["model"]["canonical_jepa_action_agreement"] == 1.0
    assert "regime:Trend" in metrics["model"]["drawdown_attribution"]
    assert json.loads((artifact / "manifest.json").read_text())["offline_only"] is True


def test_capability_evaluation_rejects_coverage_mismatch(tmp_path):
    row = {"decision_ts": 1, "label": {"action": "HOLD"}}
    paths = {}
    for name, rows in (("labels", [row]), ("canonical", [row]), ("metadata", [row]), ("model", [output(row, "HOLD")]), ("baseline", []), ("refined", [output(row, "HOLD")])):
        paths[name] = tmp_path / f"{name}.jsonl"; write(paths[name], rows)
    result = subprocess.run([sys.executable, str(SCRIPT), "--model-output", str(paths["model"]), "--baseline-output", str(paths["baseline"]), "--refined-output", str(paths["refined"]), "--canonical-jepa", str(paths["canonical"]), "--strategy-labels", str(paths["labels"]), "--metadata", str(paths["metadata"]), "--artifact-dir", str(tmp_path / "out")], capture_output=True, text=True)
    assert result.returncode != 0
