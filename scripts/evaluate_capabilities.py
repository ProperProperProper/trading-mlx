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
    if any(row.get(field) in (None, "") for field in ("symbol", "venue", "timeframe")):
        raise ValueError("keyed records require symbol, venue, and timeframe")
    value = row.get("decision_ts", row.get("decision_at"))
    if value is None:
        raise ValueError("record missing decision timestamp")
    if isinstance(value, bool):
        raise ValueError("invalid decision timestamp")
    if isinstance(value, (int, float)):
        value = float(value)
        if not math.isfinite(value): raise ValueError("invalid decision timestamp")
    else:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if parsed.tzinfo is None: raise ValueError("timestamp must include timezone")
        value = parsed.timestamp()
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

def key_digest(values):
    keys = sorted(json.dumps(item, sort_keys=True, separators=(",", ":")) for item in values)
    return "sha256:" + hashlib.sha256("\n".join(keys).encode()).hexdigest()

def action_of(row):
    if row.get("canonical_action") in {"LONG", "SHORT", "HOLD"}:
        return row["canonical_action"]
    if isinstance(row.get("label"), dict):
        return row["label"].get("action")
    try:
        return decision(row)["action"]
    except ValueError:
        return row.get("action")

def target_size(row):
    value = row.get("label", row)
    if not isinstance(value, dict) or "size_pct" not in value:
        return None, "missing"
    size = value["size_pct"]
    if isinstance(size, bool) or not isinstance(size, (int, float)) or not math.isfinite(size) or not 0 <= size <= 100:
        return None, "invalid"
    return float(size), None

def outcome_value(row):
    outcome = row.get("trade_outcome", row.get("outcome"))
    if isinstance(outcome, dict):
        outcome = outcome.get("net_pnl", outcome.get("net_return", outcome.get("return_pct", outcome.get("pnl"))))
    if isinstance(outcome, bool) or not isinstance(outcome, (int, float)) or not math.isfinite(outcome):
        return None
    return float(outcome)

def drawdown_attribution(values):
    """Report only explicit per-record entry/exit attribution.

    This evaluator has no equity replay, so it never infers drawdown from
    actions or aggregate outcomes. Producers may attach
    ``trade_outcome.drawdown_attribution`` or ``outcome.drawdown_attribution``.
    """
    components = []
    records = values.values() if isinstance(values, dict) else values
    for row in records:
        outcome = row.get("trade_outcome", row.get("outcome"))
        attribution = outcome.get("drawdown_attribution") if isinstance(outcome, dict) else None
        if not isinstance(attribution, dict) or not all(name in attribution for name in ("entry", "exit")):
            return {"supported": False, "reason": "missing_explicit_entry_exit_components", "record_count": len(values)}
        item = {name: attribution[name] for name in ("entry", "exit")}
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0 for value in item.values()):
            raise ValueError("drawdown attribution components must be finite and non-negative")
        components.append(item)
    totals = {name: sum(item[name] for item in components) for name in ("entry", "exit")}
    total = sum(totals.values())
    return {"supported": True, "method": "explicit_record_drawdown_components", "record_count": len(values),
            "entry": {"total": totals["entry"], "share": totals["entry"] / total if total else 0.0},
            "exit": {"total": totals["exit"], "share": totals["exit"] / total if total else 0.0},
            "total_attributed_drawdown": total}

def capability_metrics(values, labels, canonical, metadata):
    pairs = [(values[k], labels[k], canonical[k], metadata[k]) for k in labels]
    valid = [(out, lab, jepa, meta) for out, lab, jepa, meta in pairs if action_of(lab) in {"LONG", "SHORT", "HOLD"}]
    actions = [action_of(out) for out, _, _, _ in valid]
    target = [action_of(lab) for _, lab, _, _ in valid]
    jepa_actions = [action_of(jepa) for _, _, jepa, _ in valid]
    sizes = [decision(out)["size_pct"] for out, _, _, _ in valid]
    target_sizes = []
    missing_target_sizes = invalid_target_sizes = 0
    for _, lab, _, _ in valid:
        size, error = target_size(lab)
        if error == "missing": missing_target_sizes += 1
        elif error == "invalid": invalid_target_sizes += 1
        else: target_sizes.append(size)
    size_errors = [abs(decision(out)["size_pct"] - target_size(lab)[0]) for out, lab, _, _ in valid if target_size(lab)[1] is None]
    outcomes = []
    missing_outcomes = invalid_outcomes = 0
    for _, lab, _, meta in valid:
        outcome_source = meta if any(name in meta for name in ("trade_outcome", "outcome")) else lab
        if not any(name in outcome_source for name in ("trade_outcome", "outcome")):
            missing_outcomes += 1
        else:
            outcome = outcome_value(outcome_source)
            if outcome is None: invalid_outcomes += 1
            else: outcomes.append(outcome)
    return {
        "records": len(pairs), "scored_records": len(valid),
        "action_accuracy": sum(a == b for a, b in zip(actions, target)) / len(valid) if valid else 0.0,
        "canonical_jepa_coverage": sum(a in {"LONG", "SHORT", "HOLD"} for a in jepa_actions) / len(valid) if valid else 0.0,
        "canonical_jepa_agreement": (sum(a == b for a, b in zip(actions, jepa_actions) if b in {"LONG", "SHORT", "HOLD"}) / sum(b in {"LONG", "SHORT", "HOLD"} for b in jepa_actions) if any(b in {"LONG", "SHORT", "HOLD"} for b in jepa_actions) else None),
        "mean_absolute_size_error": sum(size_errors) / len(size_errors) if size_errors else 0.0,
        "target_size_records": len(target_sizes),
        "missing_target_size_records": missing_target_sizes,
        "invalid_target_size_records": invalid_target_sizes,
        "profitable_outcome_records": sum(x > 0 for x in outcomes),
        "outcome_records": len(outcomes),
        "missing_outcome_records": missing_outcomes,
        "invalid_outcome_records": invalid_outcomes,
        "profitable_outcome_coverage": sum(x > 0 for x in outcomes) / len(valid) if valid else 0.0,
        "shared_drawdown_attribution_reference": drawdown_attribution(metadata),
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
        for value in model + baseline + refined:
            decision(value)
    else:
        for value in model + baseline + refined:
            decision(value)
        sources = keyed(labels, "strategy label")
        output_maps = {name: keyed(values, name + " output") for name, values in (("model", model), ("baseline", baseline), ("refined", refined))}
        for name, values in (("canonical JEPA", canonical), ("metadata", metadata)):
            if set(keyed(values, name)) != set(sources): raise ValueError(f"{name} coverage differs from strategy labels")
        for name, values in output_maps.items():
            if set(values) != set(sources): raise ValueError(f"{name} output keys do not match capability inputs")
            for value in values.values(): decision(value)
    canonical_map = keyed(canonical, "canonical JEPA") if any("decision_ts" in item or "decision_at" in item for item in canonical) else {index: item for index, item in enumerate(canonical)}
    metadata_map = keyed(metadata, "metadata") if any("decision_ts" in item or "decision_at" in item for item in metadata) else {index: item for index, item in enumerate(metadata)}
    if set(canonical_map) != set(sources) or set(metadata_map) != set(sources):
        raise ValueError("canonical JEPA and metadata coverage differs from strategy labels")
    metrics = {name: capability_metrics(values, sources, canonical_map, metadata_map) for name, values in output_maps.items()}
    metrics["comparison"] = {name: {"action_accuracy_delta_vs_baseline": values["action_accuracy"] - metrics["baseline"]["action_accuracy"], **({"canonical_agreement_delta_vs_baseline": values["canonical_jepa_agreement"] - metrics["baseline"]["canonical_jepa_agreement"]} if isinstance(values["canonical_jepa_agreement"], (int, float)) and isinstance(metrics["baseline"]["canonical_jepa_agreement"], (int, float)) else {})} for name, values in metrics.items() if name in {"model", "refined"}}
    manifest={"schema":"trading-mlx.capability-evaluation.v1","offline_only":True,"training_run":False,"records":len(model),"keyed_records":bool(any("decision_ts" in item or "decision_at" in item for item in labels)),"key_count":len(sources),"key_digest":key_digest(sources),"inputs":{str(p):digest(p) for p in paths},"comparisons":{"model_vs_baseline":len(model),"model_vs_refined":len(model)},"metrics":metrics}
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
