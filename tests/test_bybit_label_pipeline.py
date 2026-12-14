import json, subprocess
from pathlib import Path

ROOT = Path(__file__).parents[1]
PREP = ROOT / "scripts/prepare_jepa_training_data.sh"

def write(path, rows):
    path.write_text("\n".join(json.dumps(x) for x in rows) + "\n")

def latent(t, split="train"):
    return {"schema_version":"neural-jepa-v1","split":split,"symbol":"BTCUSDT","venue":"BYBIT","timeframe":"4m","decision_ts":t,"available_at":t,"event_at":t,"latent_vector":[.1,.2]}

def label(t):
    return {"schema_version":"bybit-trading-mlx-decision-v1","episode_id":f"e-{t}","symbol":"BTCUSDT","venue":"BYBIT","timeframe":"4m","decision_ts":t,"label":{"action":"LONG","size_pct":10,"stop_loss_pct":1,"take_profit_pct":2,"rationale":"causal strategy signal"},"provenance":{"completed_candles_only":True,"next_candle_execution":True}}

def run(tmp, labels, latents, *extra):
    lp, xp = tmp/"labels.jsonl", tmp/"latents.jsonl"
    write(lp, labels); write(xp, latents)
    write(tmp/"labels.jsonl.refinements.json", [{
        "candidate_id": "fixture", "profit": 3.0, "max_drawdown": 1.0,
        "strategy_spec_hash": "sha256:strategy",
        "attribution": {"entry": "custom", "exit": "custom"},
        "provenance": {"completed_candles_only": True, "next_candle_execution": True,
                        "source_report_hash": "sha256:report", "candle_data_hash": "fnv1a64:candles"},
        "reward_metadata": {"objective": "profit_minus_lambda_max_drawdown", "lambda": 1.0,
                            "profit": 3.0, "max_drawdown": 1.0, "reward": 2.0},
    }])
    return subprocess.run([str(PREP),"--labels",str(lp),"--latents",str(xp),"--output-dir",str(tmp/"out"),"--skip-export",*extra],capture_output=True,text=True)

def test_dry_run_and_strict_join(tmp_path):
    r=run(tmp_path,[label(100)],[latent(100)],"--dry-run")
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout)["counts"]["train"] == 1

def test_missing_label_fails_closed(tmp_path):
    r=run(tmp_path,[],[latent(100)])
    assert r.returncode != 0 and "label" in (r.stderr+r.stdout).lower()

def test_extra_label_fails_closed(tmp_path):
    r=run(tmp_path,[label(100),label(200)],[latent(100)])
    assert r.returncode != 0

def test_paper_snapshot_rejected(tmp_path):
    lp,xp=tmp_path/"labels.jsonl",tmp_path/"latents.jsonl"
    write(lp,[label(100)]); write(xp,[latent(100)])
    bad=tmp_path/"paper-bars.sqlite3"; bad.write_bytes(b"")
    r=subprocess.run([str(PREP),"--bars-snapshot",str(bad),"--research-dir",str(tmp_path),"--latents",str(xp),"--output-dir",str(tmp_path/"out")],capture_output=True,text=True)
    assert r.returncode != 0

def test_attribution_uses_full_series_key_and_persists_refinement_hashes(tmp_path):
    labels=[label(100), label(200), label(300), label(100)]
    labels[1].update({"episode_id":"btc-200"})
    labels[2].update({"episode_id":"btc-300"})
    labels[3].update({"symbol":"ETHUSDT","venue":"OFFLINE","timeframe":"1m","episode_id":"eth-100"})
    latents=[latent(100), latent(200), latent(300), latent(100)]
    latents[3].update({"symbol":"ETHUSDT","venue":"OFFLINE","timeframe":"1m"})
    result=run(tmp_path, labels, latents)
    assert result.returncode == 0, result.stderr
    manifest=json.loads((tmp_path/"out"/"manifest.json").read_text())
    provenance=manifest["refinement_provenance"]
    assert len(provenance["sha256"]) == 64
    assert len(provenance["risk_targets_sha256"]) == 64
    rows=[]
    for split in ("train", "valid", "test"):
        rows.extend(json.loads(x) for x in (tmp_path/"out"/f"{split}.metadata.jsonl").read_text().splitlines())
    assert {(row["symbol"],row["venue"],row["timeframe"]) for row in rows} == {("BTCUSDT","BYBIT","4m"), ("ETHUSDT","OFFLINE","1m")}

def test_naive_timestamp_is_rejected(tmp_path):
    bad=label("2024-01-01T00:00:00")
    result=run(tmp_path, [bad], [latent(0)])
    assert result.returncode != 0
