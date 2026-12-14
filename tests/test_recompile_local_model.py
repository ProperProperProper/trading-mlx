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
    assert "Offline command:" in result.stdout
    assert result.returncode == 2 and "missing executable" in result.stderr
    assert not output.exists()
