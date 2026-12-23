import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1]/"scripts"))
from evaluate_capabilities import drawdown_attribution, evaluate

def test_capability_attribution_requires_explicit_outcomes():
    assert drawdown_attribution([{"action": "HOLD"}])["supported"] is False
    result = drawdown_attribution([
        {"trade_outcome": {"drawdown_attribution": {"entry": 2.0, "exit": 1.0}}},
        {"outcome": {"drawdown_attribution": {"entry": 1.0, "exit": 2.0}}},
    ])
    assert result["supported"] is True
    assert result["entry"]["total"] == 3.0
    assert result["exit"]["share"] == 0.5

def test_capability_evaluation_is_offline_and_hashed(tmp_path):
    paths=[]
    for i in range(6):
        value = {"action":"HOLD", "size_pct":0, "stop_loss_pct":1, "take_profit_pct":2, "rationale":"offline"}
        p=tmp_path/f"input{i}.jsonl"; p.write_text(json.dumps(value)+"\n"); paths.append(p)
    out=tmp_path/"evaluation"; m=evaluate(*paths,out)
    assert m["offline_only"] is True and m["records"] == 1
    assert (out/"capability_metrics.json").is_file()

def test_capability_evaluation_rejects_count_mismatch(tmp_path):
    paths=[]
    for i in range(6):
        p=tmp_path/f"input{i}.jsonl"; p.write_text((json.dumps({"x":1})+"\n") * (i+1)); paths.append(p)
    try: evaluate(*paths,tmp_path/"out")
    except ValueError as exc: assert "counts" in str(exc)
    else: raise AssertionError("mismatched outputs accepted")

def test_capability_evaluation_joins_numeric_and_iso_timestamps(tmp_path):
    label = {"decision_ts": 1704067200, "symbol": "BTCUSDT", "venue": "BYBIT", "timeframe": "4m", "label": {"action": "HOLD"}}
    keyed = {"decision_at": "2024-01-01T00:00:00Z", "symbol": "BTCUSDT", "venue": "BYBIT", "timeframe": "4m"}
    decision = dict(keyed, action="HOLD", size_pct=0, stop_loss_pct=1, take_profit_pct=2, rationale="offline")
    paths = []
    for i, values in enumerate(([decision], [decision], [decision], [keyed], [label], [keyed])):
        path = tmp_path / f"input{i}.jsonl"; path.write_text(json.dumps(values[0]) + "\n"); paths.append(path)
    manifest = evaluate(*paths, tmp_path / "out")
    assert manifest["records"] == 1 and manifest["keyed_records"] is True


def test_capability_metrics_compare_canonical_action_and_metadata_outcome(tmp_path):
    key = {"decision_ts": 1, "symbol": "BTCUSDT", "venue": "BYBIT", "timeframe": "4m"}
    output = dict(key, action="LONG", size_pct=10, stop_loss_pct=1, take_profit_pct=2, rationale="offline")
    labels = dict(key, label={"action": "LONG", "size_pct": 10})
    canonical = dict(key, canonical_action="LONG")
    metadata = dict(key, trade_outcome={"net_pnl": 2.0})
    paths = []
    for index, value in enumerate((output, output, output, canonical, labels, metadata)):
        path = tmp_path / f"metric{index}.jsonl"; path.write_text(json.dumps(value) + "\n"); paths.append(path)
    evaluate(*paths, tmp_path / "out")
    metrics = json.loads((tmp_path / "out" / "capability_metrics.json").read_text())["models"]["model"]
    assert metrics["action_accuracy"] == 1.0
    assert metrics["canonical_jepa_agreement"] == 1.0
    assert metrics["profitable_outcome_records"] == 1

def test_capability_evaluation_rejects_invalid_decision(tmp_path):
    value = {"decision_ts": 1, "action": "HOLD", "size_pct": 5, "stop_loss_pct": 1, "take_profit_pct": 2, "rationale": "bad"}
    paths = []
    for i in range(6):
        path = tmp_path / f"input{i}.jsonl"; path.write_text(json.dumps(value) + "\n"); paths.append(path)
    try: evaluate(*paths, tmp_path / "out")
    except ValueError as exc: assert "HOLD" in str(exc)
    else: raise AssertionError("invalid decision accepted")

def test_capability_metrics_report_missing_and_invalid_target_sizes(tmp_path):
    key = {"decision_ts": 1, "symbol": "BTCUSDT", "venue": "BYBIT", "timeframe": "4m"}
    output = dict(key, action="LONG", size_pct=10, stop_loss_pct=1, take_profit_pct=2, rationale="offline")
    labels = dict(key, label={"action": "LONG"})
    canonical = dict(key, canonical_action="LONG")
    metadata = dict(key, trade_outcome={"net_pnl": 1.0})
    paths = []
    for index, value in enumerate((output, output, output, canonical, labels, metadata)):
        path = tmp_path / f"size{index}.jsonl"; path.write_text(json.dumps(value) + "\n"); paths.append(path)
    evaluate(*paths, tmp_path / "out")
    metrics = json.loads((tmp_path / "out" / "capability_metrics.json").read_text())["models"]["model"]
    assert metrics["mean_absolute_size_error"] == 0.0
    assert metrics["missing_target_size_records"] == 1
    assert metrics["invalid_target_size_records"] == 0

def test_capability_metrics_use_all_scored_records_for_outcome_coverage(tmp_path):
    key = {"symbol": "BTCUSDT", "venue": "BYBIT", "timeframe": "4m"}
    outputs = []
    labels = []
    canonical = []
    metadata = []
    for timestamp, outcome in ((1, {"net_pnl": 2.0}), (2, None)):
        record_key = dict(key, decision_ts=timestamp)
        outputs.append(dict(record_key, action="LONG", size_pct=10, stop_loss_pct=1, take_profit_pct=2, rationale="offline"))
        labels.append(dict(record_key, label={"action": "LONG", "size_pct": 10}))
        canonical.append(dict(record_key, canonical_action="LONG"))
        metadata.append(dict(record_key, **({"trade_outcome": outcome} if outcome is not None else {})))
    paths = []
    for index, values in enumerate((outputs, outputs, outputs, canonical, labels, metadata)):
        path = tmp_path / f"outcome{index}.jsonl"; path.write_text("\n".join(json.dumps(value) for value in values) + "\n"); paths.append(path)
    evaluate(*paths, tmp_path / "out")
    metrics = json.loads((tmp_path / "out" / "capability_metrics.json").read_text())["models"]["model"]
    assert metrics["profitable_outcome_records"] == 1
    assert metrics["profitable_outcome_coverage"] == 0.5
    assert metrics["missing_outcome_records"] == 1
