import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parents[1]/"scripts"))
from build_dataset import build,SCHEMA_VERSION
from validate_dataset import validate

def write(p,rows): p.write_text("\n".join(json.dumps(x) for x in rows)+"\n")
def args(bt,jf,out,balance=True): return type("A",(),{"backtest_input":bt,"jepa_input":jf,"output_dir":out,"seed":42,"balance":balance})()
def fixtures(tmp,n=10):
 bt=tmp/"backtest.jsonl"; jf=tmp/"jepa.jsonl"
 write(bt,[{"episode_id":f"e{i}","decision_at":f"2024-01-01T00:{i:02d}:00Z","symbol":"BTCUSDT","venue":"offline","timeframe":"1h","label":{"action":"LONG","size_pct":10,"stop_loss_pct":1,"take_profit_pct":2},"market":{"price":100+i}} for i in range(n)])
 write(jf,[{"available_at":f"2024-01-01T00:{i:02d}:00Z","event_at":f"2024-01-01T00:{i:02d}:00Z","symbol":"BTCUSDT","venue":"offline","timeframe":"1h","regime":"trending_up","latent_summary":{"momentum":i/10}} for i in range(n)])
 return bt,jf
def test_build_schema_sidecars_hashes_and_split(tmp_path):
 bt,jf=fixtures(tmp_path); out=tmp_path/"data"; m=build(args(bt,jf,out))
 assert m["schema"]==SCHEMA_VERSION and m["counts"]=={"train":7,"valid":1,"test":2}; assert not validate(out,True)
 x=json.loads((out/"train.jsonl").read_text().splitlines()[0]); a=json.loads(x["messages"][2]["content"]); assert set(a)=={"action","size_pct","stop_loss_pct","take_profit_pct","rationale"}
 assert len((out/"train.metadata.jsonl").read_text().splitlines())==7 and m["output_sha256"]["train"]
def test_future_missing_and_instrument_mismatch_rejected(tmp_path):
 bt,jf=fixtures(tmp_path,3); write(jf,[{"available_at":"2024-01-01T01:00:00Z","event_at":"2024-01-01T01:00:00Z","symbol":"ETHUSDT","timeframe":"1h","regime":"x"}]); m=build(args(bt,jf,tmp_path/"d")); assert m["counts"]=={"train":0,"valid":0,"test":0}; assert m["rejections"]["missing_or_future_feature"]==3
def test_duplicate_forbidden_and_strict_labels(tmp_path):
 bt,jf=fixtures(tmp_path,2); write(bt,[{"episode_id":"e0","decision_at":"2024-01-01T00:00:00Z","label":{"action":"BAD","size_pct":1,"stop_loss_pct":1,"take_profit_pct":1}},{"episode_id":"e1","decision_at":"2024-01-01T00:01:00Z","paper_trading":True}]); write(jf,[{"available_at":"2024-01-01T00:00:00Z","event_at":"2024-01-01T00:00:00Z","regime":"x"},{"available_at":"2024-01-01T00:00:00Z","event_at":"2024-01-01T00:00:00Z","regime":"x"}]); m=build(args(bt,jf,tmp_path/"d")); assert m["rejections"]["paper_or_live_field"]==1 and m["rejections"]["duplicate_feature_key"]==1
def test_timezone_and_jepa_invariants_rejected(tmp_path):
 bt,jf=fixtures(tmp_path,1); write(bt,[{"episode_id":"e0","decision_at":"2024-01-01T00:00:00","label":{"action":"HOLD","size_pct":0,"stop_loss_pct":0,"take_profit_pct":0}}]); m=build(args(bt,jf,tmp_path/"d")); assert m["counts"]["test"]==0 and any("naive timestamp" in k for k in m["rejections"])
def test_deterministic_training_balance(tmp_path):
 bt,jf=fixtures(tmp_path,10); fs=[json.loads(x) for x in jf.read_text().splitlines()];
 for i,x in enumerate(fs): x["regime"]="a" if i%2==0 else "b"
 write(jf,fs); one=tmp_path/"one"; two=tmp_path/"two"; build(args(bt,jf,one)); build(args(bt,jf,two)); assert (one/"train.jsonl").read_bytes()==(two/"train.jsonl").read_bytes(); assert json.loads((one/"manifest.json").read_text())["regime_counts"]["train"]=={"a":3,"b":3}
