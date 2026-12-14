import json, subprocess, sys
import pytest
from pathlib import Path
ROOT=Path(__file__).parents[1]; S=ROOT/"scripts"
def run(*a): return subprocess.run([sys.executable,*map(str,a)],capture_output=True,text=True)
def valid(): return {"action":"LONG","size_pct":10,"stop_loss_pct":1,"take_profit_pct":2,"rationale":"point-in-time"}
def test_evaluate_and_manifest(tmp_path):
    t=tmp_path/"test"; o=tmp_path/"out"; t.write_text("{}\n"); o.write_text(json.dumps(valid())+"\n"); art=tmp_path/"evaluation"
    assert run(S/"evaluate_model.py","--test-input",t,"--outputs",o,"--artifact-dir",art).returncode==0
    assert json.loads((art/"manifest.json").read_text())["temperature"]==0
def test_evaluate_rejects_bad_output(tmp_path):
    t,o=tmp_path/"t",tmp_path/"o"; t.write_text("{}\n"); o.write_text(json.dumps({**valid(),"action":"HOLD"})+"\n")
    assert run(S/"evaluate_model.py","--test-input",t,"--outputs",o,"--artifact-dir",tmp_path/"a").returncode!=0
def test_replay_requires_explicit_costs(tmp_path):
    d,b=tmp_path/"d",tmp_path/"b"; d.write_text(json.dumps({**valid(),"decision_ts":100})+"\n"); b.write_text(json.dumps({"ts":100,"entry":100,"exit":101})+"\n")
    assert run(S/"replay_backtest.py","--decisions",d,"--bars",b,"--output",tmp_path/"r").returncode!=0
    assert run(S/"replay_backtest.py","--decisions",d,"--bars",b,"--output",tmp_path/"r","--fee-bps","1","--slippage-bps","1","--funding-bps","0").returncode==0

def test_replay_joins_by_timestamp_not_position(tmp_path):
    d,b=tmp_path/"d",tmp_path/"b"; out=tmp_path/"r"
    d.write_text(json.dumps({**valid(),"decision_ts":200})+"\n")
    b.write_text(json.dumps({"ts":100,"entry":100,"exit":100})+"\n"+json.dumps({"ts":200,"entry":100,"exit":110})+"\n")
    assert run(S/"replay_backtest.py","--decisions",d,"--bars",b,"--output",out,"--fee-bps","0","--slippage-bps","0","--funding-bps","0").returncode==0
    assert json.loads(out.read_text())["total_return"] == pytest.approx(0.01)

def test_replay_rejects_non_object_jsonl_records(tmp_path):
    d,b=tmp_path/"d",tmp_path/"b"
    d.write_text("[]\n")
    b.write_text(json.dumps({"ts":1,"entry":1,"exit":1})+"\n")
    result = run(S/"replay_backtest.py","--decisions",d,"--bars",b,"--output",tmp_path/"r","--fee-bps","0","--slippage-bps","0","--funding-bps","0")
    assert result.returncode != 0
    assert "must be an object" in result.stderr
