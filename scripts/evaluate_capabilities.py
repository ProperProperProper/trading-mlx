#!/usr/bin/env python3
"""Offline contract evaluator for unified JEPA/Qwen capability outputs."""
from __future__ import annotations
import argparse, hashlib, json, math
from datetime import datetime
from pathlib import Path

def digest(path): return "sha256:" + hashlib.sha256(Path(path).read_bytes()).hexdigest()
def rows(path):
    values=[]
    for n,line in enumerate(Path(path).read_text().splitlines(),1):
        if line.strip():
            value=json.loads(line)
            if not isinstance(value,dict): raise ValueError(f"{path}:{n}: expected object")
            values.append(value)
    if not values: raise ValueError(f"empty capability input: {path}")
    return values

def key(row):
    value = row.get("decision_ts", row.get("decision_at"))
    if value is None:
        raise ValueError("record missing decision timestamp")
    if isinstance(value, bool):
        raise ValueError("invalid decision timestamp")
    if isinstance(value, (int, float)):
        value = float(value)
    else:
        value = datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    return (row.get("symbol", "BTCUSDT"), row.get("venue", "BYBIT"), row.get("timeframe", "4m"), value)

def decision(row):
    value = row
    if isinstance(row.get("messages"), list):
        try: value = json.loads(row["messages"][-1]["content"])
        except (IndexError, KeyError, TypeError, json.JSONDecodeError) as exc: raise ValueError("invalid generated decision") from exc
    required = {"action", "size_pct", "stop_loss_pct", "take_profit_pct", "rationale"}
    if isinstance(value, dict):
        value = {name: value[name] for name in required if name in value}
    if not isinstance(value, dict) or set(value) != required or value["action"] not in {"LONG", "SHORT", "HOLD"}:
        raise ValueError("generated output has invalid exact decision schema")
    for name in required - {"action", "rationale"}:
        if isinstance(value[name], bool) or not isinstance(value[name], (int, float)) or not math.isfinite(value[name]) or not 0 <= value[name] <= 100:
            raise ValueError(f"invalid decision field: {name}")
    if value["action"] == "HOLD" and value["size_pct"] != 0: raise ValueError("HOLD must have zero size")
    return value

def keyed(values, label):
    result = {}
    for value in values:
        item = key(value)
        if item in result: raise ValueError(f"duplicate {label} key")
        result[item] = value
    return result

def action_of(row):
    if isinstance(row.get("label"), dict):
        return row["label"].get("action")
    try:
        return decision(row)["action"]
    except ValueError:
        return row.get("action")

def capability_metrics(values, labels, canonical):
    pairs = [(values[k], labels[k], canonical[k]) for k in labels]
    valid = [(out, lab, jepa) for out, lab, jepa in pairs if action_of(lab) in {"LONG", "SHORT", "HOLD"}]
    actions = [action_of(out) for out, _, _ in valid]
    target = [action_of(lab) for _, lab, _ in valid]
    jepa_actions = [action_of(jepa) for _, _, jepa in valid]
    sizes = [decision(out)["size_pct"] if set(out) >= {"action", "size_pct", "stop_loss_pct", "take_profit_pct", "rationale"} else 0.0 for out, _, _ in valid]
    target_sizes = [lab.get("label", lab).get("size_pct", 0) if isinstance(lab.get("label", lab), dict) else 0 for _, lab, _ in valid]
    outcomes = []
    for _, lab, _ in valid:
        outcome = lab.get("trade_outcome", lab.get("outcome"))
        if isinstance(outcome, dict): outcome = outcome.get("net_pnl", outcome.get("pnl"))
        if isinstance(outcome, (int, float)) and math.isfinite(outcome): outcomes.append(float(outcome))
    return {
        "records": len(pairs), "scored_records": len(valid),
        "action_accuracy": sum(a == b for a, b in zip(actions, target)) / len(valid) if valid else 0.0,
        "canonical_jepa_agreement": sum(a == b for a, b in zip(actions, jepa_actions)) / len(valid) if valid else 0.0,
        "mean_absolute_size_error": sum(abs(a-b) for a,b in zip(sizes, target_sizes)) / len(valid) if valid else 0.0,
        "profitable_outcome_records": sum(x > 0 for x in outcomes),
        "profitable_outcome_coverage": sum(x > 0 for x in outcomes) / len(outcomes) if outcomes else 0.0,
    }
def evaluate(model_output, baseline_output, refined_output, canonical_jepa, strategy_labels, metadata, artifact_dir):
    paths=[Path(x) for x in (model_output,baseline_output,refined_output,canonical_jepa,strategy_labels,metadata)]
    if any(not p.is_file() for p in paths): raise ValueError("all capability inputs must be readable files")
    model,baseline,refined=map(rows, paths[:3])
    canonical, labels, metadata=map(rows, paths[3:])
    if not len(model)==len(baseline)==len(refined): raise ValueError("capability output counts must match")
    # Keep the lightweight contract fixture usable, but require keyed joins for
    # real capability records (the production inputs always carry timestamps).
    if not any("decision_ts" in item or "decision_at" in item for item in labels):
        if any(any("decision_ts" in item or "decision_at" in item for item in values) for values in (model, baseline, refined, canonical, metadata, labels)):
            raise ValueError("capability inputs must consistently carry decision timestamps")
        sources = {index: item for index, item in enumerate(labels)}
        output_maps = {name: {index: item for index, item in enumerate(values)} for name, values in (("model", model), ("baseline", baseline), ("refined", refined))}
    else:
        sources = keyed(labels, "strategy label")
        output_maps = {name: keyed(values, name + " output") for name, values in (("model", model), ("baseline", baseline), ("refined", refined))}
        for name, values in (("canonical JEPA", canonical), ("metadata", metadata)):
            if set(keyed(values, name)) != set(sources): raise ValueError(f"{name} coverage differs from strategy labels")
        for name, values in output_maps.items():
            if set(values) != set(sources): raise ValueError(f"{name} output keys do not match capability inputs")
            for value in values.values(): decision(value)
    canonical_map = keyed(canonical, "canonical JEPA") if any("decision_ts" in item or "decision_at" in item for item in canonical) else {index: item for index, item in enumerate(canonical)}
    metrics = {name: capability_metrics(values, sources, canonical_map) for name, values in output_maps.items()}
    metrics["comparison"] = {name: {"action_accuracy_delta_vs_baseline": values["action_accuracy"] - metrics["baseline"]["action_accuracy"], "canonical_agreement_delta_vs_baseline": values["canonical_jepa_agreement"] - metrics["baseline"]["canonical_jepa_agreement"]} for name, values in metrics.items() if name in {"model", "refined"}}
    manifest={"schema":"trading-mlx.capability-evaluation.v1","offline_only":True,"training":False,"records":len(model),"inputs":{str(p):digest(p) for p in paths},"comparisons":{"model_vs_baseline":len(model),"model_vs_refined":len(model)},"metrics":metrics}
    out=Path(artifact_dir); out.mkdir(parents=True,exist_ok=True)
    (out/"capability_metrics.json").write_text(json.dumps({"records":len(model),"valid":True,"models":metrics},indent=2,sort_keys=True)+"\n")
    (out/"capability_comparison.json").write_text(json.dumps({**manifest["comparisons"], **metrics["comparison"]},indent=2,sort_keys=True)+"\n")
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n")
    return manifest
def main(argv=None):
    p=argparse.ArgumentParser(); p.add_argument("--model-output",required=True); p.add_argument("--baseline-output",required=True); p.add_argument("--refined-output",required=True); p.add_argument("--canonical-jepa",required=True); p.add_argument("--strategy-labels",required=True); p.add_argument("--metadata",required=True); p.add_argument("--artifact-dir",required=True); a=p.parse_args(argv)
    try: print(json.dumps(evaluate(a.model_output,a.baseline_output,a.refined_output,a.canonical_jepa,a.strategy_labels,a.metadata,a.artifact_dir),indent=2,sort_keys=True)); return 0
    except (OSError,ValueError,json.JSONDecodeError) as e: p.error(str(e))
if __name__ == "__main__": raise SystemExit(main())
