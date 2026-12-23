import json, os, stat, subprocess, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1]/"scripts"))
from export_unified_jepa import export
from local_qwen_inference import infer

def test_unified_jepa_export_is_hashed_and_offline(tmp_path):
    ck=tmp_path/"jepa.safetensors"; meta=tmp_path/"jepa.safetensors.json"; data=tmp_path/"data.json"
    ck.write_bytes(b"weights"); meta.write_text("{}"); data.write_text(json.dumps({"schema":"dataset"}))
    out=tmp_path/"capability"; manifest=export(ck,meta,data,out)
    assert manifest["schema"] == "trading-mlx.unified-jepa.v1" and manifest["offline_only"] is True
    assert (out/"manifest.json").is_file() and manifest["checkpoint"]["sha256"].startswith("sha256:")

def test_deterministic_fixture_inference_writes_manifest(tmp_path):
    model=tmp_path/"model"; model.mkdir(); (model/"config.json").write_text("{}")
    inputs=tmp_path/"inputs.jsonl"; inputs.write_text(json.dumps({"messages":[{"role":"system","content":"x"},{"role":"user","content":"state"},{"role":"assistant","content":""}]})+"\n")
    generator=tmp_path/"generator"; generator.write_text("#!/bin/sh\nprintf '{\\\"action\\\":\\\"HOLD\\\",\\\"size_pct\\\":0}'\n"); generator.chmod(stat.S_IRWXU)
    out=tmp_path/"outputs.jsonl"; m=infer(model,inputs,out,str(generator))
    assert m["temperature"] == 0 and json.loads(out.read_text())["raw_output"].startswith('{"action"')
    assert json.loads((tmp_path/"inference-manifest.json").read_text())["offline_only"] is True
    assert not list(tmp_path.glob(".*.staging*"))

def test_inference_refuses_existing_output(tmp_path):
    model=tmp_path/"model"; model.mkdir(); inputs=tmp_path/"inputs"; inputs.write_text(json.dumps({"prompt":"x"})+"\n")
    output=tmp_path/"out"; output.write_text("old")
    try: infer(model, inputs, output)
    except ValueError as exc: assert "output" in str(exc)
    else: raise AssertionError("existing output accepted")

def test_inference_rejects_non_executable_generator(tmp_path):
    model=tmp_path/"model"; model.mkdir(); inputs=tmp_path/"inputs"; inputs.write_text(json.dumps({"prompt":"x"})+"\n")
    generator=tmp_path/"generator"; generator.write_text("not executable")
    try: infer(model, inputs, tmp_path/"out", str(generator))
    except ValueError as exc: assert "not an executable" in str(exc)
    else: raise AssertionError("non-executable generator accepted")

def test_cli_does_not_require_ml_or_live_dependencies(tmp_path):
    result=subprocess.run([sys.executable, str(Path(__file__).parents[1]/"scripts/local_qwen_inference.py"), "--help"],capture_output=True,text=True)
    assert result.returncode == 0 and "--generator" in result.stdout
