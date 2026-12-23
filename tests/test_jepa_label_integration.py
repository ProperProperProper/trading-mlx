import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from integrate_jepa_labels import integrate

def latent(ts=100, split="train"):
    return {"schema_version":"neural-jepa-v1","split":split,"symbol":"BTCUSDT","venue":"BYBIT","timeframe":"4m","decision_ts":ts,"available_ts":ts,"latent_vector":[.1,.2]}

def label(ts=100, action="LONG"):
    return {"decision_ts":ts,"symbol":"BTCUSDT","venue":"BYBIT","timeframe":"4m","label":{"action":action,"size_pct":10,"stop_loss_pct":1,"take_profit_pct":2,"rationale":"explicit historical strategy label","trade_outcome":{"net_pnl":1.2}}}

def write(p, value):
    p.write_text("\n".join(json.dumps(x) for x in value) + "\n")

def test_join_preserves_split_and_sidecar(tmp_path):
    l, y = tmp_path / "latents.jsonl", tmp_path / "labels.jsonl"; write(l, [latent(100,"train"), latent(200,"test")]); write(y, [label(100), label(200,"HOLD")])
    out=tmp_path/"out"; m=integrate(l,y,out)
    assert m["counts"] == {"train":1,"valid":0,"test":1}
    rec=json.loads((out/"train.jsonl").read_text()); assert json.loads(rec["messages"][2]["content"])["action"] == "LONG"
    meta=json.loads((out/"test.metadata.jsonl").read_text()); assert meta["split"] == "test" and meta["trade_outcome"]["net_pnl"] == 1.2

def test_rejects_duplicate_and_missing_future_labels(tmp_path):
    l,y=tmp_path/"l.jsonl",tmp_path/"y.jsonl"; write(l,[latent(100),latent(200),latent(300)])
    future=label(200); future["available_at"]="1970-01-01T00:03:21Z"
    write(y,[label(100),label(100),future]); m=integrate(l,y,tmp_path/"o")
    assert m["counts"]["train"] == 1 and m["rejections"]

def test_rejects_forbidden_and_aggregate_only_labels(tmp_path):
    l,y=tmp_path/"l.jsonl",tmp_path/"y.jsonl"; write(l,[latent()]); write(y,[{"decision_ts":100,"metrics":{"profit_factor":2}}])
    m=integrate(l,y,tmp_path/"o"); assert m["counts"]["train"] == 0

def test_rejects_future_latent_availability(tmp_path):
    l,y=tmp_path/"l.jsonl",tmp_path/"y.jsonl"
    z=latent(100); z["available_at"]=200
    write(l,[z]); write(y,[label(100)])
    m=integrate(l,y,tmp_path/"out")
    assert any("invalid" in key for key in m["rejections"])
