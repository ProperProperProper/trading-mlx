import json
import time
import sys
from pathlib import Path
from urllib.request import urlopen
from http.server import ThreadingHTTPServer

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from dashboard import collect_status, make_handler
from dashboard_backend import bars_metadata


def test_collect_status_is_read_only_and_reports_pipeline(tmp_path):
    (tmp_path / "data").mkdir(); (tmp_path / "data/manifest.json").write_text(json.dumps({"counts": {"train": 2}}))
    (tmp_path / "data/train.jsonl").write_text("{}\n")
    status = collect_status(tmp_path)
    assert status["offline_only"] is True and status["read_only"] is True
    assert status["training"]["status"] == "dataset-ready"
    assert status["training"]["splits"]["train"]["exists"] is True


def test_http_dashboard_and_json_endpoint(tmp_path):
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(tmp_path))
    try:
        import threading
        threading.Thread(target=server.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{server.server_address[1]}"
        assert "trading-mlx" in urlopen(base + "/", timeout=2).read().decode()
        payload = json.loads(urlopen(base + "/api/status", timeout=2).read())
        assert payload["offline_only"] is True
    finally:
        server.shutdown(); server.server_close()


def test_orchestrator_state_is_read_only_and_normalized(tmp_path):
    state = tmp_path / "orchestrator-state.json"
    state.write_text(json.dumps({"status": "paused", "stage": "risk-targets", "last_run_at": "2026-01-01T00:00:00Z", "errors": "none", "next_action": "review"}))
    before = state.read_bytes()
    status = collect_status(tmp_path)
    assert status["orchestrator"]["status"] == "paused"
    assert status["orchestrator"]["current_stage"] == "risk-targets"
    assert status["orchestrator"]["last_run"] == "2026-01-01T00:00:00Z"
    assert status["orchestrator"]["errors"] == ["none"]
    assert status["orchestrator"]["next_action"] == "review"
    assert state.read_bytes() == before


def test_custom_state_path_is_supported(tmp_path):
    state = tmp_path / "custom.json"
    state.write_text(json.dumps({"state": "running", "current_stage": "export", "last_run": time.time()}))
    status = collect_status(tmp_path, state)
    assert status["orchestrator"]["status"] == "running"
    assert status["orchestrator"]["current_stage"] == "export"


def test_dashboard_ignores_default_state_symlink_outside_root(tmp_path):
    external = tmp_path.parent / "external-state.json"
    external.write_text(json.dumps({"status": "running", "current_stage": "external"}))
    root = tmp_path / "dashboard-root"
    root.mkdir()
    (root / "orchestrator-state.json").symlink_to(external)
    status = collect_status(root)
    assert status["orchestrator"]["status"] == "unavailable"
    assert status["orchestrator"]["current_stage"] is None


def test_stale_running_state_is_not_reported_as_active(tmp_path):
    state = tmp_path / "orchestrator-state.json"
    state.write_text(json.dumps({"status": "running", "current_stage": "train", "last_run": time.time() - 3600}))
    orchestrator = collect_status(tmp_path)["orchestrator"]
    assert orchestrator["status"] == "stale"
    assert orchestrator["reported_status"] == "running"
    assert orchestrator["stale"] is True
    assert orchestrator["next_action"] == "restart_orchestrator"
    assert "stale" in orchestrator["errors"][-1]


def test_running_state_without_heartbeat_is_stale(tmp_path):
    state = tmp_path / "orchestrator-state.json"
    state.write_text(json.dumps({"status": "running", "current_stage": "train"}))
    orchestrator = collect_status(tmp_path)["orchestrator"]
    assert orchestrator["status"] == "stale"
    assert orchestrator["age_seconds"] is None


def test_dashboard_discovers_evaluation_manifests_under_artifacts(tmp_path):
    evaluation = tmp_path / "artifacts" / "evaluation-run"
    evaluation.mkdir(parents=True)
    (evaluation / "manifest.json").write_text(json.dumps({"kind": "offline_evaluation"}))
    status = collect_status(tmp_path)
    assert status["evaluation"]["status"] == "available"
    assert status["evaluation"]["manifests"][0]["exists"] is True


def test_dashboard_reports_capability_evaluation(tmp_path):
    evaluation = tmp_path / "evaluation"; evaluation.mkdir()
    (evaluation / "manifest.json").write_text(json.dumps({"schema": "trading-mlx.capability-evaluation.v1", "records": 3}))
    status = collect_status(tmp_path)
    assert status["capability_evaluation"]["status"] == "available"


def test_dashboard_discovers_capability_manifest_under_custom_artifacts(tmp_path):
    evaluation = tmp_path / "artifacts" / "custom-evaluation"
    evaluation.mkdir(parents=True)
    (evaluation / "manifest.json").write_text(json.dumps({"schema": "trading-mlx.capability-evaluation.v1", "records": 3}))
    status = collect_status(tmp_path)
    assert status["capability_evaluation"]["status"] == "available"


def test_backend_requires_artifact_root_for_bars_metadata(tmp_path):
    database = tmp_path / "bars.sqlite3"
    import sqlite3
    with sqlite3.connect(database) as db:
        db.execute("create table bars (symbol text, tf text, ts integer, o real, h real, l real, c real, v real)")
    try:
        bars_metadata(database)  # type: ignore[call-arg]
    except TypeError:
        pass
    else:
        raise AssertionError("bars_metadata must require an artifact root")
