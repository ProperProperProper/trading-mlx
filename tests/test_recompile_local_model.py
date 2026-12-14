import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
SCRIPT = ROOT / "scripts" / "recompile_local_model.py"

def fixture(tmp_path):
    model = tmp_path / "model"; adapter = tmp_path / "adapter"
    model.mkdir(); adapter.mkdir(); (adapter / "adapter_config.json").write_text(json.dumps({"fine_tune_type": "lora"}))
    return model, adapter, tmp_path / "fused-model"

def run(model, adapter, output, *extra):
    return subprocess.run([sys.executable, str(SCRIPT), "--model", str(model), "--adapter", str(adapter), "--output", str(output), *extra], capture_output=True, text=True)

def test_dry_run_and_optional_flags(tmp_path):
    model, adapter, output = fixture(tmp_path)
    result = run(model, adapter, output, "--dequantize", "--export-gguf", str(tmp_path / "gguf"))
    assert result.returncode == 0 and "--dequantize" in result.stdout and "--export-gguf" in result.stdout and "--gguf-path" in result.stdout
    assert "--execute" in result.stdout and not output.exists()
    assert not (tmp_path / "recompilation-manifest.json").exists()

def test_huggingface_model_reference_is_allowed_in_dry_run(tmp_path):
    _, adapter, _ = fixture(tmp_path)
    result = run(Path("mlx-community/Qwen2.5-Coder-7B-Instruct-4bit"), adapter, tmp_path / "fused")
    assert result.returncode == 0
    assert "mlx-community/Qwen2.5-Coder-7B-Instruct-4bit" in result.stdout

def test_rejects_forbidden_and_missing_paths(tmp_path):
    model, adapter, output = fixture(tmp_path); bad = tmp_path / "paper_runtime_model"; bad.mkdir()
    result = run(bad, adapter, output)
    assert result.returncode == 2 and "refusing" in result.stderr
    result = run(tmp_path / "missing", adapter, output)
    assert result.returncode == 2 and "does not exist" in result.stderr

def test_execute_is_explicit_and_checks_binary(tmp_path):
    model, adapter, output = fixture(tmp_path)
    env = os.environ.copy()
    env["MLX_FUSE_BIN"] = str(tmp_path / "missing-fuser")
    result = subprocess.run([sys.executable, str(SCRIPT), "--model", str(model), "--adapter", str(adapter), "--output", str(output), "--execute"], env=env, capture_output=True, text=True)
    assert result.returncode == 2 and "not an executable" in result.stderr
    assert not output.exists()

def test_dry_run_rejects_non_executable_fuser_override(tmp_path, monkeypatch):
    model, adapter, output = fixture(tmp_path)
    monkeypatch.setenv("MLX_FUSE_BIN", str(tmp_path / "missing-fuser"))
    result = run(model, adapter, output)
    assert result.returncode == 2 and "not an executable" in result.stderr

def test_execute_writes_deterministic_manifest_with_hashes(tmp_path):
    model, adapter, output = fixture(tmp_path)
    fuser = tmp_path / "fake-fuser"
    fuser.write_text("#!/bin/sh\nmkdir -p \"$6\"\nprintf fused > \"$6/weights.safetensors\"\n")
    fuser.chmod(0o755)
    dataset = tmp_path / "data"; dataset.mkdir(); (dataset / "manifest.json").write_text("data")
    jepa = tmp_path / "jepa"; jepa.mkdir(); (jepa / "manifest.json").write_text("jepa")
    env = os.environ.copy(); env["MLX_FUSE_BIN"] = str(fuser)
    result = subprocess.run([sys.executable, str(SCRIPT), "--model", str(model), "--adapter", str(adapter), "--output", str(output), "--dataset", str(dataset), "--jepa", str(jepa), "--execute"], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    manifest = json.loads((tmp_path / "recompilation-manifest.json").read_text())
    assert manifest["mode"] == "execute"
    assert manifest["dataset"]["sha256"].startswith("sha256:")
    assert manifest["jepa"]["sha256"].startswith("sha256:")
    assert manifest["outputs"]["fused_model"]["sha256"].startswith("sha256:")
    assert not list(tmp_path.glob(".*.staging*"))
