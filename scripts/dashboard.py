#!/usr/bin/env python3
"""Read-only local status dashboard for the offline trading-mlx pipeline."""
from __future__ import annotations

import argparse
import json
import sqlite3
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from dashboard_backend import artifact_inventory, bars_metadata

ORCHESTRATOR_STALE_AFTER_SECONDS = 15 * 60


def _state_timestamp(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) if value == value and abs(value) != float("inf") else None
    if isinstance(value, str):
        text = value.strip()
        try:
            numeric = float(text)
            return numeric if numeric == numeric and abs(numeric) != float("inf") else None
        except ValueError:
            try:
                parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
                if parsed.tzinfo is None:
                    return None
                return parsed.astimezone(timezone.utc).timestamp()
            except ValueError:
                return None
    return None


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
    candidates = [path if path is None else path.resolve() for path in candidates]
    candidates = [path for path in candidates if path is None or path == root or root in path.parents]
    if state_path is not None:
        state_path = state_path.resolve()
        if state_path != root and root not in state_path.parents:
            raise ValueError("state path escapes dashboard root")
    for path in candidates:
        if path is not None and path.is_file():
            raw = _json(path) or {}
            errors = raw.get("errors", raw.get("error", []))
            if not isinstance(errors, list): errors = [errors]
            status = raw.get("status", raw.get("state", "unknown"))
            last_run = raw.get("last_run", raw.get("last_run_at", raw.get("updated_at")))
            observed_at = _state_timestamp(last_run)
            age = None if observed_at is None else max(0.0, time.time() - observed_at)
            stale = status == "running" and (age is None or age > ORCHESTRATOR_STALE_AFTER_SECONDS)
            if stale:
                status = "stale"
                errors = [*errors, "orchestrator state is stale; no recent heartbeat"]
            return {"status": status, "reported_status": raw.get("status", raw.get("state", "unknown")), "current_stage": raw.get("current_stage", raw.get("stage")), "last_run": last_run, "age_seconds": age, "stale": stale, "errors": errors, "next_action": raw.get("next_action") or ("restart_orchestrator" if stale else None), "state_path": str(path)}, path
    return {"status": "unavailable", "reported_status": "unavailable", "current_stage": None, "last_run": None, "age_seconds": None, "stale": False, "errors": [], "next_action": None, "state_path": str(candidates[0]) if candidates else None}, None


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


HTML = """<!doctype html><html><head><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'><title>Offline MLX Training — trading-mlx</title>
<style>:root{color-scheme:dark}body{font:15px system-ui,-apple-system,sans-serif;background:#0f141c;color:#e8edf5;max-width:1280px;margin:0 auto;padding:28px 22px}h1{font-size:2.2rem;margin:0}.sub,.muted{color:#9aa7ba}.banner{margin:18px 0;padding:14px 18px;background:#182333;border:1px solid #30435d;border-radius:12px;display:flex;gap:28px;flex-wrap:wrap}.metric b{display:block;font-size:1.1rem}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:14px}.card{background:#182333;border:1px solid #30435d;border-radius:12px;padding:18px;min-height:145px}.card h2{font-size:1.15rem;margin:0 0 12px}.status{font-weight:700;font-size:1.05rem}.ok{color:#70e0a0}.warn{color:#ffd479}.muted{color:#a8b5c8}.summary{margin:10px 0;color:#d5deeb}.kv{display:grid;grid-template-columns:auto 1fr;gap:5px 12px;color:#b9c7d9}.kv span:nth-child(odd){color:#8798ae}details{margin-top:14px}summary{cursor:pointer;color:#9db4d2}pre{white-space:pre-wrap;overflow:auto;max-height:230px;font-size:.75rem;color:#b7c4d8;background:#101923;padding:10px;border-radius:7px}</style></head>
<body><h1>Offline MLX Training</h1><div class=sub>Offline, read-only pipeline · blind walk-forward backtests · refreshes every 5 seconds</div><div id=app>Loading…</div>
<script>const labels={jepa:'JEPA',training:'Training dataset',refinement:'Strategy refinement',evaluation:'Evaluation',capability_evaluation:'Capability evaluation',recompilation:'Recompilation',orchestrator:'Orchestrator'};
function esc(s){return String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'})[c])}function good(s){return ['ready','dataset-ready','available','complete','running'].includes(s)}function card(k,v){v=v||{};let s=v.status||'unknown', detail=v.manifest||v.artifacts||v.manifests||v;let summary=k==='training'&&v.manifest?.counts?Object.entries(v.manifest.counts).map(([a,b])=>`${esc(a)}: ${esc(b)}`).join(' · '):k==='orchestrator'?`Stage: ${esc(v.current_stage||'—')} · Next: ${esc(v.next_action||'—')}`:Array.isArray(detail)?`${detail.length} item(s)`:'';return `<section class=card><h2>${esc(labels[k]||k)}</h2><div class='status ${good(s)?'ok':s==='not-run'||s==='unavailable'?'warn':'muted'}'>${esc(s)}</div><div class=summary>${summary||'No additional summary available'}</div><details><summary>Technical details</summary><pre>${esc(JSON.stringify(detail,null,2))}</pre></details></section>`}
async function load(){try{let d=await fetch('/api/status').then(r=>r.json()),o=d.orchestrator||{};app.innerHTML=`<div class=banner><div class=metric><span class=muted>Pipeline</span><b class=${good(o.status)?'ok':'warn'}>${esc(o.status||'unknown')}</b></div><div class=metric><span class=muted>Current stage</span><b>${esc(o.current_stage||'idle')}</b></div><div class=metric><span class=muted>Mode</span><b>Offline / read-only</b></div><div class=metric><span class=muted>Last refresh</span><b>${new Date().toLocaleTimeString()}</b></div></div><div class=grid>${Object.keys(labels).map(k=>card(k,d[k])).join('')}</div>`}catch(e){app.innerHTML='<p class=warn>Dashboard temporarily unavailable; retrying…</p>'}}load();setInterval(load,5000)</script></body></html>"""


def make_handler(root: Path, bars_db: Path | None = None, state_path: Path | None = None):
    class Handler(BaseHTTPRequestHandler):
        def _json(self, producer):
            try:
                value = producer()
                status = 200
            except (OSError, ValueError, json.JSONDecodeError, sqlite3.Error):
                value = {"error": "request could not be completed"}
                status = 400
            body = json.dumps(value, sort_keys=True).encode()
            self.send_response(status); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
        def do_GET(self):
            request_path = self.path.split("?", 1)[0]
            if request_path == "/api/status":
                self._json(lambda: collect_status(root, state_path))
            elif request_path == "/api/artifacts":
                self._json(lambda: {"artifacts": artifact_inventory(root)})
            elif request_path == "/api/bars" and bars_db is not None:
                self._json(lambda: bars_metadata(bars_db, root))
            elif request_path in ("/", "/index.html"):
                body = HTML.encode(); self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8"); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
            else: self.send_error(404)
        def do_POST(self):
            self._json(lambda: (_ for _ in ()).throw(ValueError("read-only")))
        def do_PUT(self):
            self._json(lambda: (_ for _ in ()).throw(ValueError("read-only")))
        def do_PATCH(self):
            self._json(lambda: (_ for _ in ()).throw(ValueError("read-only")))
        def do_DELETE(self):
            self._json(lambda: (_ for _ in ()).throw(ValueError("read-only")))
        def do_HEAD(self):
            self.send_response(405); self.send_header("Allow", "GET"); self.end_headers()
        def log_message(self, *_): pass
    return Handler


def main(argv=None):
    p = argparse.ArgumentParser(description="Serve a read-only trading-mlx dashboard")
    p.add_argument("--root", type=Path, default=Path(__file__).parents[1]); p.add_argument("--host", default="127.0.0.1"); p.add_argument("--port", type=int, default=8765)
    p.add_argument("--bars-db", type=Path)
    p.add_argument("--state", "--orchestrator-state", dest="state", type=Path)
    args = p.parse_args(argv)
    if args.host not in {"127.0.0.1", "localhost", "::1"}:
        p.error("dashboard is local-only; host must be loopback")
    root = args.root.resolve()
    def contained(path: Path | None) -> Path | None:
        if path is None: return None
        resolved = path.resolve()
        if resolved != root and root not in resolved.parents:
            p.error(f"path must be inside dashboard root: {path}")
        return resolved
    server = ThreadingHTTPServer((args.host, args.port), make_handler(root, contained(args.bars_db), contained(args.state)))
    print(f"Read-only dashboard: http://{args.host}:{server.server_address[1]}")
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close()
    return 0


if __name__ == "__main__": raise SystemExit(main())
