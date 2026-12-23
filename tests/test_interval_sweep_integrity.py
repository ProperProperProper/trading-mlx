import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from run_jepa_interval_sweep import file_hash, record_artifact_integrity, validate_completed_interval


def _complete(tmp_path: Path):
    output = tmp_path / "1m"
    output.mkdir()
    (output / "neural_jepa.safetensors").write_bytes(b"weights")
    weights_hash = file_hash(output / "neural_jepa.safetensors")
    (output / "neural_jepa.safetensors.json").write_text(json.dumps({"checkpoint_sha256": weights_hash}) + "\n")
    row = {
        "schema_version": "neural-jepa-capability-v1", "split": "test", "symbol": "BTCUSDT",
        "venue": "BYBIT", "timeframe": "1m", "decision_ts": 60, "available_ts": 60,
        "latent_vector": [0.1], "capabilities": {"uncertainty": [0.1], "regime_logits": [0.0],
        "counterfactual": {"entry": 0.0, "exit": 0.0, "exposure_grid": 0.0, "drawdown": 0.0}},
        "provenance": {"source_db_sha256": "source"},
    }
    (output / "latents.jsonl").write_text(json.dumps(row) + "\n")
    config = {"symbol": "BTCUSDT", "timeframe": "1m", "window": 32, "horizon": 3,
              "steps": 1000, "seed": 42, "batch_size": 32, "learning_rate": 0.001,
              "ema_decay": 0.996, "output_dir": str(output)}
    manifest = {"source_sha256": "source", "timeframe": "1m", "config": config}
    (output / "manifest.json").write_text(json.dumps(manifest) + "\n")
    record_artifact_integrity(output, manifest)
    return output, {"timeframe": "1m", "config": config}


def test_completed_interval_requires_hashes_and_valid_jsonl(tmp_path):
    output, expected = _complete(tmp_path)
    assert validate_completed_interval(output, expected, "source")

    latents = output / "latents.jsonl"
    latents.write_text('{"corrupt": true}\n')
    assert not validate_completed_interval(output, expected, "source")


def test_completed_interval_rejects_tampered_checkpoint(tmp_path):
    output, expected = _complete(tmp_path)
    (output / "neural_jepa.safetensors").write_bytes(b"tampered")
    assert not validate_completed_interval(output, expected, "source")
