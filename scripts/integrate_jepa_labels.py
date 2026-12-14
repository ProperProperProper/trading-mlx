#!/usr/bin/env python3
"""Strict offline join of neural JEPA latents and explicit strategy labels."""
from __future__ import annotations

import argparse, hashlib, json, math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA = "trading-mlx.jepa-labels.v1"
LATENT_SCHEMAS = {"neural-jepa-v1", "neural-jepa-capability-v1"}
SYSTEM = "You are a disciplined BTC perpetuals trading assistant. Output structured JSON with action, size_pct, stop_loss_pct, take_profit_pct, and rationale."
KEYS = ("action", "size_pct", "stop_loss_pct", "take_profit_pct", "rationale")
# Keep provenance fields such as `shared_order_engine` valid; reject concrete
# order/fill/position state fields instead of substring-matching harmless
# causal replay metadata.
FORBIDDEN = {"paper", "paper_trading", "paper-trade", "live", "live_trading", "order_id", "exchange_order", "fill", "position"}

def records(path: str | Path):
    p = Path(path)
    if p.suffix.lower() == ".jsonl":
        with p.open(encoding="utf-8") as f:
            for n, line in enumerate(f, 1):
                if line.strip():
                    try: yield n, json.loads(line)
                    except json.JSONDecodeError as e: raise ValueError(f"{p}:{n}: invalid JSON") from e
    else:
        value = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(value, list):
            yield from enumerate(value, 1)
        elif isinstance(value, dict) and isinstance(value.get("records"), list):
            yield from enumerate(value["records"], 1)
        else:
            raise ValueError("label input must be a JSON array, records object, or JSONL")

def ts(v: Any) -> float:
    if isinstance(v, bool): raise ValueError("invalid timestamp")
    if isinstance(v, (int, float)): return float(v)
    d = datetime.fromisoformat(str(v).replace("Z", "+00:00"))
    if d.tzinfo is None: raise ValueError("naive timestamp rejected")
    return d.timestamp()

def iso(v: float) -> str: return datetime.fromtimestamp(v, timezone.utc).isoformat().replace("+00:00", "Z")
def canon(v: Any) -> str: return json.dumps(v, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
def digest(v: Any) -> str: return hashlib.sha256(canon(v).encode()).hexdigest()

def forbidden(v: Any, key: str = "") -> bool:
    text = key.lower().replace("-", "_")
    if text in FORBIDDEN: return True
    if isinstance(v, dict): return any(forbidden(x, str(k)) for k, x in v.items())
    if isinstance(v, list): return any(forbidden(x, key) for x in v)
    return isinstance(v, str) and v.lower() in FORBIDDEN

def finite_pct(v: Any, name: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or not 0 <= float(v) <= 100:
        raise ValueError(f"invalid {name}")
    return float(v)

def _decision(r: dict) -> Any:
    for k in ("decision_ts", "decision_at", "signal_ts", "signal_at", "signal_timestamp"):
        if k in r: return r[k]
    raise ValueError("missing decision/signal timestamp")

def _key(r: dict) -> tuple:
    return (r.get("symbol", "BTCUSDT"), r.get("venue", "offline"), r.get("timeframe", "4m"), ts(_decision(r)))

def integrate(latent_input: str | Path, label_input: str | Path, output_dir: str | Path) -> dict:
    if forbidden(str(latent_input)) or forbidden(str(label_input)): raise ValueError("forbidden paper/live/order input path")
    latents, labels, rejected = {}, {}, {}
    def reject(reason): rejected[reason] = rejected.get(reason, 0) + 1
    for line, r in records(latent_input):
        try:
            if not isinstance(r, dict) or forbidden(r): raise ValueError("paper_or_live_field")
            if r.get("schema_version") not in LATENT_SCHEMAS: raise ValueError("invalid_latent_schema")
            if "split" not in r or r["split"] not in {"train", "valid", "test"}: raise ValueError("invalid_split")
            if not isinstance(r.get("latent_vector"), list) or not r["latent_vector"]: raise ValueError("invalid_latent_vector")
            if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(float(x)) for x in r["latent_vector"]): raise ValueError("invalid_latent_vector")
            k = _key(r)
            for availability in ("available_at", "available_ts"):
                if availability in r and ts(r[availability]) > k[3]: raise ValueError("future_latent")
            if k in latents: raise ValueError("duplicate_latent_key")
            latents[k] = r
        except (ValueError, TypeError): reject("line_%d_invalid" % line)
    for line, r in records(label_input):
        try:
            if not isinstance(r, dict) or forbidden(r): raise ValueError("paper_or_live_field")
            k = _key(r)
            if k in labels: raise ValueError("duplicate_label_key")
            d = k[3]
            if "available_at" in r and ts(r["available_at"]) > d: raise ValueError("future_label")
            label = r.get("label", r)
            label_container = set(KEYS) | {"trade_outcome", "outcome", "label_method", "label_horizon", "label_horizon_end"}
            identity = {"decision_ts", "decision_at", "signal_ts", "signal_at", "signal_timestamp", "symbol", "venue", "timeframe", "available_at"}
            if not isinstance(label, dict) or set(label) - label_container - (identity if label is r else set()): raise ValueError("invalid_label_schema")
            if set(KEYS) - set(label): raise ValueError("missing_label_field")
            if label["action"] not in {"LONG", "SHORT", "HOLD"}: raise ValueError("invalid_action")
            finite_pct(label["size_pct"], "size_pct"); finite_pct(label["stop_loss_pct"], "stop_loss_pct"); finite_pct(label["take_profit_pct"], "take_profit_pct")
            if not isinstance(label["rationale"], str) or not label["rationale"].strip(): raise ValueError("invalid_rationale")
            if "label_horizon_end" in label and ts(label["label_horizon_end"]) <= d: raise ValueError("invalid_label_horizon")
            if not any(k in r for k in ("label", "action")): raise ValueError("missing_explicit_label")
            labels[k] = r
        except (ValueError, TypeError): reject("line_%d_invalid" % line)
    rows = []
    for k, z in latents.items():
        if k not in labels: reject("missing_label"); continue
        lab = labels[k]; label = lab.get("label", lab)
        answer = {x: label[x] for x in KEYS}
        user = "Market State:\n{}\n\nJEPA Latent Summary:\n{}".format(canon({"symbol": k[0], "timeframe": k[2]}), canon({"latent_vector": z["latent_vector"]}))
        chat = {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}, {"role": "assistant", "content": canon(answer)}]}
        meta = {"example_id": digest({"latent": z, "label": lab}), "decision_at": iso(k[3]), "symbol": k[0], "venue": k[1], "timeframe": k[2], "split": z["split"], "latent_schema": z["schema_version"], "label_source_hash": digest(lab), "latent_source_hash": digest(z), "label_method": label.get("label_method"), "trade_outcome": label.get("trade_outcome", label.get("outcome"))}
        rows.append((k[3], meta["example_id"], z["split"], chat, meta))
    rows.sort(key=lambda x: (x[0], x[1])); out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "valid", "test"):
        part = [x for x in rows if x[2] == split]
        (out / f"{split}.jsonl").write_text("".join(json.dumps(x[3], ensure_ascii=False) + "\n" for x in part))
        (out / f"{split}.metadata.jsonl").write_text("".join(json.dumps(x[4], ensure_ascii=False) + "\n" for x in part))
    manifest = {"schema": SCHEMA, "latent_schemas": sorted(LATENT_SCHEMAS), "counts": {s: sum(x[2] == s for x in rows) for s in ("train", "valid", "test")}, "rejections": rejected, "explicit_labels_only": True, "aggregate_metrics_not_used": True}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest

def main():
    p = argparse.ArgumentParser(); p.add_argument("--latents", required=True); p.add_argument("--labels", required=True); p.add_argument("--output-dir", required=True)
    args = p.parse_args()
    try: print(json.dumps(integrate(args.latents, args.labels, args.output_dir), indent=2))
    except (ValueError, OSError) as e: p.error(str(e))
if __name__ == "__main__": main()
