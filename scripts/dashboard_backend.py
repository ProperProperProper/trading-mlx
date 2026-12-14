#!/usr/bin/env python3
"""Local, read-only dashboard backend for offline trading-mlx artifacts.

This module only reads files under an explicit artifact root and, optionally,
the allowlisted ``bars``/``market_events`` tables in a SQLite snapshot. It
does not import or invoke MLX, Rust, exchange, paper, or execution code.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

FORBIDDEN = ("state.sqlite", "paper", "live", "order", "execution", "fallback")
ALLOWED_ARTIFACT_SUFFIXES = {".json", ".jsonl", ".csv", ".safetensors", ".gguf"}


def _safe_path(path: Path, root: Path) -> Path:
    root = root.resolve()
    candidate = path.resolve()
    if any(term in str(candidate).lower() for term in FORBIDDEN):
        raise ValueError("forbidden runtime/paper/live path")
    if candidate != root and root not in candidate.parents:
        raise ValueError("path escapes dashboard root")
    return candidate


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def artifact_inventory(root: str | Path) -> list[dict[str, Any]]:
    """Return safe metadata only; never return artifact contents."""
    base = Path(root).resolve()
    if not base.is_dir():
        raise ValueError("artifact root must be a directory")
    rows = []
    for path in sorted(base.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in ALLOWED_ARTIFACT_SUFFIXES:
            continue
        safe = _safe_path(path, base)
        rows.append({
            "name": str(safe.relative_to(base)),
            "bytes": safe.stat().st_size,
            "sha256": _sha256(safe),
        })
    return rows


def _manifest_summary(root: Path, relative: str) -> dict[str, Any]:
    path = _safe_path(root / relative, root)
    if path.suffix != ".json" or not path.is_file():
        raise ValueError("manifest must be an existing JSON file under root")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("manifest must contain a JSON object")
    safe_keys = ("kind", "schema", "schema_version", "phase", "counts", "status", "records", "valid_outputs", "seed")
    return {"name": relative, "fields": {key: value[key] for key in safe_keys if key in value}}


def dashboard_status(root: str | Path) -> dict[str, Any]:
    base = Path(root).resolve()
    manifests = []
    for path in sorted(base.rglob("manifest.json")) if base.is_dir() else []:
        try:
            manifests.append(_manifest_summary(base, str(path.relative_to(base))))
        except (OSError, ValueError, json.JSONDecodeError):
            continue
    return {
        "mode": "offline_read_only",
        "execution_enabled": False,
        "exchange_connected": False,
        "paper_trading": False,
        "artifact_root": str(base),
        "manifests": manifests,
    }


def bars_metadata(database: str | Path, root: str | Path) -> dict[str, Any]:
    """Read aggregate metadata from a copied bars.sqlite3 snapshot only."""
    path = _safe_path(Path(database), Path(root).resolve())
    if path.name != "bars.sqlite3" or any(term in str(path).lower() for term in FORBIDDEN):
        raise ValueError("only a safe copied bars.sqlite3 snapshot is allowed")
    if not path.is_file():
        raise FileNotFoundError(path)
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        tables = {row[0] for row in con.execute("select name from sqlite_master where type='table'")}
        if "bars" not in tables:
            raise ValueError("bars table is required")
        if not tables <= {"bars", "market_events", "sqlite_sequence"}:
            raise ValueError("bars snapshot contains unexpected tables")
        required_bars_columns = {"symbol", "tf", "ts", "o", "h", "l", "c", "v"}
        if not required_bars_columns <= {row[1] for row in con.execute("pragma table_info(bars)")}:
            raise ValueError("bars table has an invalid schema")
        if "market_events" in tables and not {row[1] for row in con.execute("pragma table_info(market_events)")} >= {"symbol", "kind", "ts"}:
            raise ValueError("market_events table has an invalid schema")
        groups = con.execute(
            "select symbol, tf, count(*), min(ts), max(ts) from bars group by symbol, tf order by symbol, tf"
        ).fetchall()
        events = []
        if "market_events" in tables:
            events = con.execute(
                "select symbol, kind, count(*), min(ts), max(ts) from market_events group by symbol, kind order by symbol, kind"
            ).fetchall()
        return {
            "database": str(path),
            "sha256": _sha256(path),
            "bars": [{"symbol": s, "timeframe": tf, "count": n, "first_ts": lo, "last_ts": hi} for s, tf, n, lo, hi in groups],
            "market_events": [{"symbol": s, "kind": k, "count": n, "first_ts": lo, "last_ts": hi} for s, k, n, lo, hi in events],
        }
    finally:
        con.close()


def make_handler(root: Path, database: Path | None):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, value: Any) -> None:
            payload = json.dumps(value, sort_keys=True).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):  # noqa: N802
            path = urlparse(self.path).path
            try:
                if path == "/api/status": value = dashboard_status(root)
                elif path == "/api/artifacts": value = {"artifacts": artifact_inventory(root)}
                elif path == "/api/bars":
                    if database is None: raise ValueError("bars snapshot was not configured")
                    value = bars_metadata(database, root)
                else: return self._send(404, {"error": "not_found"})
                self._send(200, value)
            except (OSError, ValueError, json.JSONDecodeError, sqlite3.Error):
                self._send(400, {"error": "request could not be completed"})

        def do_POST(self):  # noqa: N802
            self._send(405, {"error": "read_only"})

        def do_PUT(self):  # noqa: N802
            self._send(405, {"error": "read_only"})

        def do_PATCH(self):  # noqa: N802
            self._send(405, {"error": "read_only"})

        def do_DELETE(self):  # noqa: N802
            self._send(405, {"error": "read_only"})

        def do_HEAD(self):  # noqa: N802
            self.send_response(405)
            self.send_header("Allow", "GET")
            self.end_headers()

        def log_message(self, *_args):
            return

    return Handler


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline read-only trading-mlx dashboard backend")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--bars-db", type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)
    if args.host not in {"127.0.0.1", "localhost", "::1"}:
        parser.error("dashboard is local-only; host must be loopback")
    root = args.root.resolve()
    database = _safe_path(args.bars_db, root) if args.bars_db else None
    server = ThreadingHTTPServer((args.host, args.port), make_handler(root, database))
    print(f"offline dashboard listening on http://{args.host}:{args.port}")
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
