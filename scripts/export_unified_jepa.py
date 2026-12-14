#!/usr/bin/env python3
"""Export a hashed, immutable local JEPA capability package."""
from __future__ import annotations
import argparse, hashlib, json, shutil
from pathlib import Path

def digest(path: Path) -> str:
    h = hashlib.sha256()
    files = sorted(path.rglob("*") if path.is_dir() else [path], key=lambda p: str(p.relative_to(path)) if path.is_dir() else p.name)
    for f in files:
        if f.is_file(): h.update(str(f.relative_to(path) if path.is_dir() else f.name).encode()); h.update(b"\0"); h.update(f.read_bytes())
    return "sha256:" + h.hexdigest()

def export(checkpoint, checkpoint_meta, dataset_manifest, output):
    checkpoint, checkpoint_meta, dataset_manifest, output = map(Path, (checkpoint, checkpoint_meta, dataset_manifest, output))
    for path in (checkpoint, checkpoint_meta, dataset_manifest):
        if not path.is_file(): raise ValueError(f"missing artifact: {path}")
    output.mkdir(parents=True, exist_ok=True)
    shutil.copy2(checkpoint, output / "neural_jepa.safetensors")
    shutil.copy2(checkpoint_meta, output / "neural_jepa.safetensors.json")
    shutil.copy2(dataset_manifest, output / "dataset-manifest.json")
    manifest = {"schema": "trading-mlx.unified-jepa.v1", "checkpoint": {"path": "neural_jepa.safetensors", "sha256": digest(output / "neural_jepa.safetensors")}, "checkpoint_metadata": {"path": "neural_jepa.safetensors.json", "sha256": digest(output / "neural_jepa.safetensors.json")}, "dataset": {"path": "dataset-manifest.json", "sha256": digest(output / "dataset-manifest.json")}, "offline_only": True, "training": False}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest

def main(argv=None):
    p=argparse.ArgumentParser(); p.add_argument("--checkpoint",required=True,type=Path); p.add_argument("--checkpoint-meta",required=True,type=Path); p.add_argument("--dataset-manifest",required=True,type=Path); p.add_argument("--output",required=True,type=Path); a=p.parse_args(argv)
    try: print(json.dumps(export(a.checkpoint,a.checkpoint_meta,a.dataset_manifest,a.output),indent=2,sort_keys=True)); return 0
    except (OSError,ValueError) as e: p.error(str(e))
if __name__ == "__main__": raise SystemExit(main())
