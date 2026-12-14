import json, sqlite3, sys
from pathlib import Path
import pytest

ROOT=Path(__file__).parents[1]; sys.path.insert(0,str(ROOT/"scripts"))
mlx=pytest.importorskip("mlx")
from neural_jepa.pipeline import BarsReader, CausalWindowDataset, NeuralJEPA, build_manifest, export_latents, train

def make_db(tmp_path, n=80):
    p=tmp_path/"bars.sqlite3"; c=sqlite3.connect(p); c.execute("create table bars(symbol text, tf text, ts integer, o real,h real,l real,c real,v real, primary key(symbol,tf,ts))")
    for i in range(n):
        close=100+i*.1; c.execute("insert into bars values(?,?,?,?,?,?,?,?)",("BTCUSDT","4m",i*240,close-1,close+1,close-2,close,100+i))
    c.commit(); c.close(); return p

def test_reader_is_read_only_and_causal(tmp_path):
    p=make_db(tmp_path); rows=BarsReader(p).read(); assert len(rows)==80
    with pytest.raises(ValueError): BarsReader(tmp_path/"state.sqlite3")

def test_dataset_split_normalization_and_manifest(tmp_path):
    p=make_db(tmp_path); ds=CausalWindowDataset(BarsReader(p).read(),window=8,horizon=3)
    x,y,ts=ds.arrays("train"); assert x.shape[1:]==(8,5); assert y.shape[1:]==(3,5); assert max(ts)<min(ds.arrays("valid")[2])
    cfg={"window":8,"seed":7,"batch_size":4,"learning_rate":1e-3,"ema_decay":.996,"timeframe":"4m"}
    m=build_manifest(p,tmp_path, cfg,ds); assert m["source_sha256"]; assert m["purged_counts"]["train"] > 0

def test_target_encoder_initializes_from_context():
    model=NeuralJEPA(hidden=8,latent=4,horizon=3)
    def leaves(tree):
        for value in tree.values():
            if isinstance(value, dict): yield from leaves(value)
            else: yield value
    for a,b in zip(leaves(model.context.parameters()), leaves(model.target.parameters())):
        assert bool((a == b).all())

def test_configured_training_controls_are_used(tmp_path):
    model=NeuralJEPA(hidden=8,latent=4,horizon=3)
    ds=CausalWindowDataset(BarsReader(make_db(tmp_path, 80)).read(),8,3)
    with pytest.raises(ValueError): train(model,ds,steps=1,batch_size=0)

def test_purge_prevents_future_targets_crossing_boundaries(tmp_path):
    ds=CausalWindowDataset(BarsReader(make_db(tmp_path, 80)).read(),8,3)
    valid_start=min(ds.split.valid); test_start=min(ds.split.test)
    assert all(i+ds.horizon < valid_start for i in ds.split.train)
    assert all(i+ds.horizon < test_start for i in ds.split.valid)

def test_tiny_model_latent_export(tmp_path):
    p=make_db(tmp_path); ds=CausalWindowDataset(BarsReader(p).read(),8,3); model=NeuralJEPA(hidden=8,latent=4,horizon=3)
    out=tmp_path/"latents.jsonl"; export_latents(model,ds,out,p,{"test":True}); rows=[json.loads(x) for x in out.read_text().splitlines()]; assert rows and len(rows[0]["latent_vector"])==4; assert rows[0]["schema_version"]=="neural-jepa-capability-v1"; assert set(rows[0]["capabilities"]["counterfactual"]) == {"entry","exit","exposure_grid","drawdown"}; assert {row["split"] for row in rows}=={"train","valid","test"}

def test_capability_inference_has_all_heads(tmp_path):
    ds=CausalWindowDataset(BarsReader(make_db(tmp_path, 80)).read(),8,3)
    model=NeuralJEPA(hidden=8,latent=4,horizon=3)
    outputs=model(__import__("mlx").core.array(ds.arrays("test")[0][:2]))
    assert outputs["latent"].shape == (2,4)
    assert outputs["prediction"].shape == (2,3,4)
    assert outputs["capabilities"]["uncertainty"].shape == (2,3)
    assert outputs["capabilities"]["regime"].shape == (2,3)
    assert outputs["capabilities"]["counterfactual"].shape == (2,4)
