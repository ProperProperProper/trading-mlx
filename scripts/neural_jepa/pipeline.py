"""Small, auditable neural JEPA implementation using MLX.

The only supported source is a copied SQLite database whose filename is
``bars.sqlite3``.  This module never opens, writes, or discovers account state.
"""
from __future__ import annotations

import argparse, hashlib, json, math, os, sqlite3, sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

try:
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
except ImportError as exc:  # clear failure for non-Apple/non-MLX environments
    raise RuntimeError(
        "Neural JEPA requires MLX; run it with an MLX-enabled Python interpreter "
        "(set MLX_PYTHON or install mlx on this machine)"
    ) from exc


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


class BarsReader:
    """Read-only, allowlisted access to ``bars`` in a copied database."""
    def __init__(self, db_path: str | Path):
        self.path = Path(db_path).resolve()
        if self.path.name != "bars.sqlite3":
            raise ValueError("source must be a copied/read-only bars.sqlite3")
        forbidden = {part.lower() for part in self.path.parts} & {"paper", "live", "orders", "order", "state.sqlite3", "paper_state.sqlite3"}
        if forbidden:
            raise ValueError("account/paper databases are forbidden")
        if not self.path.is_file():
            raise FileNotFoundError(self.path)

    def read(self, symbol="BTCUSDT", timeframe="4m", start_ts=None, end_ts=None):
        minutes = parse_timeframe(timeframe)
        uri = f"file:{self.path}?mode=ro"
        con = sqlite3.connect(uri, uri=True)
        con.row_factory = sqlite3.Row
        try:
            source_tf = timeframe if minutes == 1 else timeframe
            q = "SELECT ts,o,h,l,c,v FROM bars WHERE symbol=? AND tf=?"
            args: list[Any] = [symbol, source_tf]
            if start_ts is not None: q += " AND ts>=?"; args.append(int(start_ts))
            if end_ts is not None: q += " AND ts<=?"; args.append(int(end_ts))
            q += " ORDER BY ts"
            rows = [dict(r) for r in con.execute(q, args)]
            if not rows and minutes > 1:
                args[1] = "1m"
                source_tf = "1m"
                rows = [dict(r) for r in con.execute(q, args)]
            if not rows: raise ValueError("no allowlisted bars matched symbol/timeframe")
            if any(not all(math.isfinite(float(r[k])) for k in ("o","h","l","c","v")) for r in rows):
                raise ValueError("non-finite OHLCV value")
            expected = minutes * 60 if not (minutes > 1 and source_tf == "1m") else 60
            if any(int(row["ts"]) % expected for row in rows):
                raise ValueError(f"bars are not aligned to {expected}-second boundaries")
            if any(int(rows[i+1]["ts"]) - int(rows[i]["ts"]) != expected for i in range(len(rows)-1)):
                raise ValueError(f"bars are not contiguous {expected}-second candles")
            return aggregate_bars(rows, minutes) if minutes > 1 else rows
        finally: con.close()


def parse_timeframe(value: str) -> int:
    """Return supported minute timeframe; only 1m through 35m is accepted."""
    text = str(value).strip().lower()
    if not text.endswith("m") or not text[:-1].isdigit():
        raise ValueError("timeframe must be an integer number of minutes, e.g. 1m")
    minutes = int(text[:-1])
    if not 1 <= minutes <= 35:
        raise ValueError("timeframe must be between 1m and 35m")
    return minutes


def aggregate_bars(rows: list[dict], minutes: int) -> list[dict]:
    """Causally aggregate contiguous 1m OHLCV candles into complete buckets."""
    if minutes == 1:
        return rows
    buckets: dict[int, list[dict]] = {}
    width = minutes * 60
    for row in rows:
        bucket = int(row["ts"]) // width * width
        buckets.setdefault(bucket, []).append(row)
    result = []
    for bucket, group in sorted(buckets.items()):
        group.sort(key=lambda item: item["ts"])
        if len(group) != minutes or any(int(group[i]["ts"]) + 60 != int(group[i + 1]["ts"]) for i in range(len(group) - 1)):
            continue
        result.append({"ts": bucket, "o": group[0]["o"], "h": max(x["h"] for x in group),
                      "l": min(x["l"] for x in group), "c": group[-1]["c"],
                      "v": sum(float(x["v"]) for x in group)})
    if not result:
        raise ValueError(f"no complete {minutes}m buckets could be formed from 1m bars")
    return result


@dataclass
class Split:
    train: list[int]; valid: list[int]; test: list[int]


class CausalWindowDataset:
    """OHLCV windows ending at decision time; targets are strictly future bars."""
    def __init__(self, bars: list[dict], window=32, horizon=3, splits=(.7,.15,.15)):
        if len(bars) <= window + horizon: raise ValueError("not enough bars for windows")
        self.bars, self.window, self.horizon = bars, int(window), int(horizon)
        import numpy as np
        raw = np.asarray([[r["o"],r["h"],r["l"],r["c"],r["v"]] for r in bars], dtype=np.float32)
        # Per-bar causal representation: relative OHLC to close, log-volume.
        x = np.empty_like(raw); x[:, :4] = raw[:, :4] / raw[:, 3:4] - 1.0; x[:, 4] = np.log1p(np.maximum(raw[:,4], 0))
        self.raw_features = x
        endpoints = list(range(window-1, len(bars)-horizon))
        n=len(endpoints); a=int(n*splits[0]); b=a+int(n*splits[1])
        # Split on decision endpoints, then purge the tail of train/valid.
        # A target is the future interval [i+1, i+horizon]; it must finish
        # before the next split begins, otherwise its target crosses a split.
        train_cut, valid_cut = endpoints[a], endpoints[b]
        train = [i for i in endpoints[:a] if i + horizon < train_cut]
        valid = [i for i in endpoints[a:b] if i + horizon < valid_cut]
        self.split = Split(train, valid, endpoints[b:])
        if not self.split.train or not self.split.valid or not self.split.test:
            raise ValueError("chronological purge left an empty split")
        self.purge = {
            "train": len(endpoints[:a]) - len(train),
            "valid": len(endpoints[a:b]) - len(valid),
            "test": 0,
        }
        import numpy as np
        train_x = np.concatenate([x[i-window+1:i+1] for i in self.split.train], axis=0)
        self.mean = train_x.mean(axis=0).astype(np.float32); self.std = np.maximum(train_x.std(axis=0), 1e-6).astype(np.float32)

    def arrays(self, name="train"):
        import numpy as np
        ids = list(range(self.window - 1, len(self.bars) - self.horizon)) if name == "all" else getattr(self.split, name)
        contexts=[]; futures=[]; timestamps=[]
        z=(self.raw_features-self.mean)/self.std
        for i in ids:
            contexts.append(z[i-self.window+1:i+1]); futures.append(z[i+1:i+1+self.horizon]); timestamps.append(int(self.bars[i]["ts"]))
        return np.asarray(contexts, np.float32), np.asarray(futures, np.float32), timestamps


class ContextEncoder(nn.Module):
    def __init__(self, features, hidden, latent):
        super().__init__(); self.fc1=nn.Linear(features, hidden); self.fc2=nn.Linear(hidden, latent)
    def __call__(self, x): return self.fc2(nn.gelu(self.fc1(x.mean(axis=1))))

class Predictor(nn.Module):
    def __init__(self, latent, hidden, horizon):
        super().__init__(); self.horizon=horizon; self.fc1=nn.Linear(latent,hidden); self.fc2=nn.Linear(hidden,latent*horizon)
    def __call__(self,z): return self.fc2(nn.gelu(self.fc1(z))).reshape((z.shape[0],self.horizon,-1))

class CapabilityHeads(nn.Module):
    """Point-in-time heads trained only from the already-causal future target."""
    def __init__(self, latent, horizon):
        super().__init__()
        self.horizon = horizon
        self.uncertainty = nn.Linear(latent, horizon)
        self.regime = nn.Linear(latent, 3)  # down / range / up
        self.counterfactual = nn.Linear(latent, 4)  # entry / exit / exposure / drawdown
    def __call__(self, z):
        return {"uncertainty": self.uncertainty(z), "regime": self.regime(z),
                "counterfactual": self.counterfactual(z)}

class NeuralJEPA(nn.Module):
    def __init__(self, features=5, hidden=64, latent=32, horizon=3):
        super().__init__(); self.context=ContextEncoder(features,hidden,latent); self.target=ContextEncoder(features,hidden,latent); self.predictor=Predictor(latent,hidden,horizon); self.capabilities=CapabilityHeads(latent,horizon); self.horizon=horizon
        self.copy_target_from_context()

    def copy_target_from_context(self):
        def copy_tree(dst, src):
            for key in src:
                if isinstance(src[key], dict):
                    copy_tree(dst[key], src[key])
                else:
                    dst[key] = src[key]
        copy_tree(self.target, self.context)
    def __call__(self, context):
        z = self.context(context)
        return {"latent": z, "prediction": self.predictor(z), "capabilities": self.capabilities(z)}
    def loss(self, context, future, capability_targets=None):
        zc=self.context(context); zt=mx.stop_gradient(self.target(future)); pred=self.predictor(zc)
        # target encoder sees one-bar future chunks, preserving multi-step targets.
        targets=mx.stack([self.target(future[:,i:i+1,:]) for i in range(self.horizon)], axis=1)
        total = mx.mean((pred-mx.stop_gradient(targets))**2)
        if capability_targets is not None:
            heads = self.capabilities(zc)
            total += 0.25 * mx.mean((heads["uncertainty"] - capability_targets["uncertainty"])**2)
            total += 0.25 * mx.mean((heads["counterfactual"] - capability_targets["counterfactual"])**2)
            # Three-class regime cross entropy, with labels derived from future returns.
            total += 0.25 * mx.mean(nn.losses.cross_entropy(heads["regime"], capability_targets["regime"]))
        return total
    def latent(self, context): return self.context(context)


def _ema(dst, src, decay):
    for k in dst.parameters():
        if isinstance(dst[k], dict): _ema(dst[k], src[k], decay)
        else: dst[k] = decay * dst[k] + (1-decay) * src[k]

def train(model, dataset, steps=100, batch_size=32, lr=1e-3, ema_decay=.996, seed=42):
    if batch_size < 1 or lr <= 0 or not 0 <= ema_decay < 1 or steps < 1:
        raise ValueError("steps/batch_size must be positive, learning_rate > 0, and 0 <= ema_decay < 1")
    mx.random.seed(seed); opt=optim.Adam(learning_rate=lr); cx, fx, _=dataset.arrays("train")
    def targets(y):
        close = y[:, :, 3]
        changes = close[:, 1:] - close[:, :-1]
        # All labels are deterministic functions of candles after the decision.
        uncertainty = mx.abs(changes) if changes.shape[1] == model.horizon else mx.abs(close)
        if uncertainty.shape[1] < model.horizon:
            uncertainty = mx.concatenate([uncertainty, uncertainty[:, -1:]], axis=1)
        cumulative = mx.cumsum(changes, axis=1)
        entry = changes[:, 0]
        exit_ = changes[:, -1]
        exposure = mx.mean(mx.abs(changes), axis=1)
        drawdown = mx.maximum(-mx.min(cumulative, axis=1), 0.0)
        cf = mx.stack([entry, exit_, exposure, drawdown], axis=1)
        total = mx.sum(changes, axis=1)
        regime = mx.where(total < -0.01, mx.zeros(total.shape, dtype=mx.int32), mx.where(total > 0.01, mx.ones(total.shape, dtype=mx.int32) * 2, mx.ones(total.shape, dtype=mx.int32)))
        return {"uncertainty": uncertainty, "counterfactual": cf, "regime": regime}
    def loss_fn(m, x, y): return m.loss(x,y,targets(y))
    value_and_grad=nn.value_and_grad(model, loss_fn)
    for step in range(steps):
        lo=(step*batch_size)%len(cx); hi=min(lo+batch_size,len(cx)); x=mx.array(cx[lo:hi]); y=mx.array(fx[lo:hi])
        loss,grads=value_and_grad(model,x,y); opt.update(model,grads); mx.eval(model.parameters(),opt.state,loss)
        _ema(model.target, model.context, ema_decay); mx.eval(model.target.parameters())
    return model

def save_checkpoint(model, path, dataset, config):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True); tmp=p.with_name(f".{p.name}.staging"); model.save_weights(str(tmp))
    if not tmp.is_file() or tmp.stat().st_size == 0: raise RuntimeError("checkpoint writer produced no valid weights")
    os.replace(tmp,p)
    meta={"config":config,"normalization":{"mean":dataset.mean.tolist(),"std":dataset.std.tolist()},"checkpoint_sha256":sha256(p)}
    mp=p.with_suffix(p.suffix+".json"); mt=mp.with_name(f".{mp.name}.staging"); mt.write_text(json.dumps(meta,indent=2,sort_keys=True)+"\n"); os.replace(mt,mp)

def load_checkpoint(model, path): model.load_weights(str(path)); return model

def infer_capabilities(model, context):
    """Run deterministic offline inference on completed-candle contexts."""
    outputs = model(mx.array(context))
    mx.eval(outputs)
    return {"latent_vector": outputs["latent"].tolist(),
            "prediction": outputs["prediction"].tolist(),
            "capabilities": {key: value.tolist() for key, value in outputs["capabilities"].items()}}

def export_latents(model, dataset, output, source_db, config):
    out=Path(output); out.parent.mkdir(parents=True,exist_ok=True); source_hash=sha256(Path(source_db)); staging=out.with_name(f".{out.name}.staging")
    assigned={i:"train" for i in dataset.split.train}; assigned.update({i:"valid" for i in dataset.split.valid}); assigned.update({i:"test" for i in dataset.split.test})
    with staging.open("w") as f:
        cx,fy,ts=dataset.arrays("all"); inferred=infer_capabilities(model, cx); vals=inferred["latent_vector"]; caps=inferred["capabilities"]
        for index,(t,v) in enumerate(zip(ts,vals)):
            split=assigned.get(dataset.window - 1 + index, "train")
            f.write(json.dumps({"schema_version":"neural-jepa-capability-v1","split":split,"symbol":config.get("symbol","BTCUSDT"),"venue":"BYBIT","timeframe":config.get("timeframe","4m"),"decision_ts":t,"available_ts":t,"latent_vector":v,"capabilities":{"uncertainty":caps["uncertainty"][index],"regime_logits":caps["regime"][index],"counterfactual":{"entry":caps["counterfactual"][index][0],"exit":caps["counterfactual"][index][1],"exposure_grid":caps["counterfactual"][index][2],"drawdown":caps["counterfactual"][index][3]}},"provenance":{"source_db_sha256":source_hash,"encoder":"NeuralJEPA","target_encoder":"EMA(ContextEncoder)","config":config}},sort_keys=True)+"\n")
        f.flush(); os.fsync(f.fileno())
    if not staging.stat().st_size: raise RuntimeError("latent exporter produced an empty artifact")
    os.replace(staging,out)

def build_manifest(source_db, output_dir, config, dataset):
    p=Path(output_dir); p.mkdir(parents=True,exist_ok=True); m={"schema_version":"neural-jepa-capability-v1","source_db":str(Path(source_db).resolve()),"source_sha256":sha256(Path(source_db)),"config":config,"architecture":{"context_encoder":True,"ema_target_encoder":True,"multi_horizon_predictor":dataset.horizon,"uncertainty_head":dataset.horizon,"regime_head":3,"counterfactual_heads":["entry","exit","exposure_grid","drawdown"]},"seed":config["seed"],"batch_size":config["batch_size"],"learning_rate":config["learning_rate"],"ema_decay":config["ema_decay"],"timeframe":config["timeframe"],"normalization":{"mean":dataset.mean.tolist(),"std":dataset.std.tolist()},"counts":{k:len(getattr(dataset.split,k)) for k in ("train","valid","test")},"purged_counts":dataset.purge}
    manifest=p/"manifest.json"; staging=manifest.with_name(f".{manifest.name}.staging"); staging.write_text(json.dumps(m,indent=2,sort_keys=True)+"\n"); os.replace(staging,manifest); return m

def main(argv=None):
    ap=argparse.ArgumentParser(); ap.add_argument("--bars-db",required=True); ap.add_argument("--output-dir",required=True); ap.add_argument("--symbol",default="BTCUSDT"); ap.add_argument("--timeframe",default="4m", type=parse_timeframe); ap.add_argument("--window",type=int,default=32); ap.add_argument("--horizon",type=int,default=3); ap.add_argument("--steps",type=int,default=100); ap.add_argument("--batch-size",type=int,default=32); ap.add_argument("--learning-rate",type=float,default=1e-3); ap.add_argument("--ema-decay",type=float,default=.996); ap.add_argument("--seed",type=int,default=42); args=ap.parse_args(argv); args.timeframe=f"{args.timeframe}m"
    bars=BarsReader(args.bars_db).read(args.symbol,args.timeframe); ds=CausalWindowDataset(bars,args.window,args.horizon); cfg=vars(args).copy(); cfg.pop("bars_db"); model=NeuralJEPA(horizon=args.horizon); train(model,ds,args.steps,args.batch_size,args.learning_rate,args.ema_decay,args.seed); out=Path(args.output_dir); save_checkpoint(model,out/"neural_jepa.safetensors",ds,cfg); export_latents(model,ds,out/"latents.jsonl",args.bars_db,cfg); build_manifest(args.bars_db,out,cfg,ds)

if __name__ == "__main__": main()
