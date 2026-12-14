#!/usr/bin/env python3
"""Read-only local status dashboard for the offline trading-mlx pipeline."""
from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from dashboard_backend import artifact_inventory, bars_metadata


def _json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text())
        return value if isinstance(value, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _file_status(path: Path) -> dict[str, Any]:
    return {"path": str(path), "exists": path.exists(), "size": path.stat().st_size if path.is_file() else 0}


def _orchestrator_state(root: Path, state_path: Path | None) -> tuple[dict[str, Any], Path | None]:
    candidates = [state_path] if state_path else [root / "orchestrator-state.json", root / "artifacts/orchestrator-state.json", root / "state/orchestrator.json", root / ".orchestrator/state.json"]
    for path in candidates:
        if path is not None and path.is_file():
            raw = _json(path) or {}
            errors = raw.get("errors", raw.get("error", []))
            if not isinstance(errors, list): errors = [errors]
            return {"status": raw.get("status", raw.get("state", "unknown")), "current_stage": raw.get("current_stage", raw.get("stage")), "last_run": raw.get("last_run", raw.get("last_run_at")), "errors": errors, "next_action": raw.get("next_action"), "state_path": str(path)}, path
    return {"status": "unavailable", "current_stage": None, "last_run": None, "errors": [], "next_action": None, "state_path": str(candidates[0]) if candidates else None}, None


def collect_status(root: str | Path, state_path: str | Path | None = None) -> dict[str, Any]:
    root = Path(root).resolve()
    data = _json(root / "data/manifest.json")
    jepa_dirs = sorted((root / "artifacts").glob("neural-jepa-*/manifest.json"))
    refinements = sorted(root.glob("**/*.refinements.json"))
    evaluation_dirs = []
    for candidate in sorted(set((root / "evaluation").glob("manifest.json")) | set((root / "artifacts").glob("**/manifest.json"))):
        manifest = _json(candidate)
        if manifest and manifest.get("kind", "").endswith("evaluation"):
            evaluation_dirs.append(candidate)
    capability_dirs = sorted(set((root / "evaluation").glob("manifest.json")) | set((root / "artifacts").glob("**/manifest.json")))
    capability = next((manifest for path in capability_dirs if (manifest := _json(path)) and manifest.get("schema") == "trading-mlx.capability-evaluation.v1"), None)
    recompilation = root / "recompilation-manifest.json"
    adapters = {name: _file_status(root / name / "adapter_config.json") for name in ("adapters-7b-trading", "adapters-0.5b-trading")}
    orchestrator, _ = _orchestrator_state(root, Path(state_path).resolve() if state_path else None)
    return {
        "offline_only": True,
        "read_only": True,
        "root": str(root),
        "jepa": {"status": "ready" if jepa_dirs else "missing", "manifests": [_file_status(p) for p in jepa_dirs]},
        "training": {"status": "dataset-ready" if data else "missing", "manifest": data, "splits": {s: _file_status(root / "data" / f"{s}.jsonl") for s in ("train", "valid", "test")}},
        "refinement": {"status": "ready" if refinements else "missing", "artifacts": [_file_status(p) for p in refinements]},
        "evaluation": {"status": "available" if evaluation_dirs else "not-run", "manifests": [_file_status(p) for p in evaluation_dirs]},
        "capability_evaluation": {"status": "available" if capability else "not-run", "manifest": capability},
        "recompilation": {"status": "complete" if recompilation.is_file() else "not-run", "manifest": _file_status(recompilation)},
        "adapters": adapters,
        "orchestrator": orchestrator,
    }


HTML = """<!doctype html><html><head><meta charset=utf-8><title>trading-mlx dashboard</title>
<style>body{font:16px system-ui;background:#10141c;color:#e8edf5;max-width:1100px;margin:2rem auto;padding:0 1rem}h1{margin-bottom:.2rem}.sub{color:#9aa7ba}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:1rem;margin-top:1.5rem}.card{background:#192231;border:1px solid #2b3a50;border-radius:10px;padding:1rem}.ok{color:#70e0a0}.muted{color:#9aa7ba}pre{white-space:pre-wrap;font-size:.8rem;color:#b7c4d8}</style></head>
<body><h1>trading-mlx</h1><div class=sub>Offline, read-only pipeline status · refreshes every 5 seconds</div><div id=app>Loading…</div>
<script>const labels={jepa:'JEPA',training:'Training dataset',refinement:'Strategy refinement',evaluation:'Evaluation',capability_evaluation:'Capability evaluation',recompilation:'Recompilation',orchestrator:'Orchestrator'};
function esc(s){return String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'})[c])}function card(k,v){let s=v.status||'unknown';let detail=v.manifest||v.artifacts||v.manifests||v;return `<section class=card><h2>${esc(labels[k]||k)}</h2><div class=${s==='ready'||s==='dataset-ready'||s==='available'||s==='complete'?'ok':'muted'}>${esc(s)}</div><pre>${esc(JSON.stringify(detail,null,2))}</pre></section>`}
async function load(){let d=await fetch('/api/status').then(r=>r.json());app.innerHTML='<div class=grid>'+Object.keys(labels).map(k=>card(k,d[k])).join('')+'</div><p class=muted>Last refresh: '+new Date().toLocaleTimeString()+'</p>'}load();setInterval(load,5000)</script></body></html>"""


def make_handler(root: Path, bars_db: Path | None = None, state_path: Path | None = None):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/api/status":
                body = json.dumps(collect_status(root, state_path), sort_keys=True).encode()
                self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
            elif self.path == "/api/artifacts":
                body = json.dumps({"artifacts": artifact_inventory(root)}, sort_keys=True).encode()
                self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
            elif self.path == "/api/bars" and bars_db is not None:
                body = json.dumps(bars_metadata(bars_db), sort_keys=True).encode()
                self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
            elif self.path in ("/", "/index.html"):
                body = HTML.encode(); self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8"); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
            else: self.send_error(404)
        def do_POST(self):
            self.send_error(405, "read-only")
        def log_message(self, *_): pass
    return Handler


def main(argv=None):
    p = argparse.ArgumentParser(description="Serve a read-only trading-mlx dashboard")
    p.add_argument("--root", type=Path, default=Path(__file__).parents[1]); p.add_argument("--host", default="127.0.0.1"); p.add_argument("--port", type=int, default=8765)
    p.add_argument("--bars-db", type=Path)
    p.add_argument("--state", "--orchestrator-state", dest="state", type=Path)
    args = p.parse_args(argv)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(args.root.resolve(), args.bars_db.resolve() if args.bars_db else None, args.state.resolve() if args.state else None))
    print(f"Read-only dashboard: http://{args.host}:{server.server_address[1]}")
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close()
    return 0


if __name__ == "__main__": raise SystemExit(main())
