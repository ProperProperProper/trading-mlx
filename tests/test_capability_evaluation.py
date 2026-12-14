import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1]/"scripts"))
from evaluate_capabilities import evaluate

def test_capability_evaluation_is_offline_and_hashed(tmp_path):
    paths=[]
    for i in range(6):
        p=tmp_path/f"input{i}.jsonl"; p.write_text(json.dumps({"action":"HOLD"})+"\n"); paths.append(p)
    out=tmp_path/"evaluation"; m=evaluate(*paths,out)
    assert m["offline_only"] is True and m["records"] == 1
    assert (out/"capability_metrics.json").is_file()

def test_capability_evaluation_rejects_count_mismatch(tmp_path):
    paths=[]
    for i in range(6):
        p=tmp_path/f"input{i}.jsonl"; p.write_text((json.dumps({"x":1})+"\n") * (i+1)); paths.append(p)
    try: evaluate(*paths,tmp_path/"out")
    except ValueError as exc: assert "counts" in str(exc)
    else: raise AssertionError("mismatched outputs accepted")
