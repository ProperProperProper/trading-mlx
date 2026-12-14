import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import orchestrate_pipeline as op


def fixture(tmp_path):
    bars = tmp_path / "bars.sqlite3"; bars.write_bytes(b"bars")
    report = tmp_path / "report.json"; report.write_text("{}")
    latents = tmp_path / "latents.jsonl"; latents.write_text("{}\n")
    return bars, report, latents


def test_dry_run_is_dependency_ordered_and_does_not_write_state(tmp_path):
    bars, report, latents = fixture(tmp_path)
    args = type("Args", (), {"bars_snapshot": str(bars), "report": str(report), "latents": str(latents), "labels": str(tmp_path / "labels.jsonl"), "output_dir": str(tmp_path / "data"), "state": str(tmp_path / "state.json"), "train": False, "execute": False, "retries": 0, "retry_delay": 0.0})()
    result = op.run_pipeline(args, runner=lambda *a, **k: (_ for _ in ()).throw(AssertionError("dry-run executed")))
    assert [row["stage"] for row in result["stages"]] == ["labels", "prepare", "validate"]
    assert not Path(args.state).exists()


def test_execute_resumes_and_hashes_state(tmp_path, monkeypatch):
    bars, report, latents = fixture(tmp_path)
    labels = tmp_path / "labels.jsonl"; refinements = Path(str(labels) + ".refinements.json")
    data = tmp_path / "data"; data.mkdir()
    for name in ("train.jsonl", "valid.jsonl", "test.jsonl", "manifest.json"):
        (data / name).write_text(name)
    scripts = {}
    for name in op.OFFLINE_SCRIPTS:
        path = tmp_path / f"{name}.script"; path.write_text("x"); scripts[name] = path
    monkeypatch.setattr(op, "OFFLINE_SCRIPTS", scripts)
    args = type("Args", (), {"bars_snapshot": str(bars), "report": str(report), "latents": str(latents), "labels": str(labels), "output_dir": str(data), "state": str(tmp_path / "state.json"), "train": False, "execute": True, "retries": 0, "retry_delay": 0.0})()
    calls = []
    def runner(command, **kwargs):
        calls.append(command)
        if command[0] == str(scripts["labels"]): labels.write_text("labels"); refinements.write_text("refine")
    first = op.run_pipeline(args, runner=runner)
    assert len(calls) == 3
    assert json.loads(Path(args.state).read_text())["stages"]["labels"]["status"] == "completed"
    second = op.run_pipeline(args, runner=runner)
    assert all(row["status"] == "skipped_completed" for row in second["stages"])


def test_forbidden_snapshot_is_rejected(tmp_path):
    bad = tmp_path / "paper-bars.sqlite3"; bad.write_bytes(b"x")
    report = tmp_path / "report.json"; report.write_text("{}")
    latents = tmp_path / "latents.jsonl"; latents.write_text("{}\n")
    args = type("Args", (), {"bars_snapshot": str(bad), "report": str(report), "latents": str(latents), "labels": str(tmp_path / "labels"), "output_dir": str(tmp_path / "data"), "state": str(tmp_path / "state"), "train": False, "execute": False, "retries": 0, "retry_delay": 0.0})()
    try:
        op.build_stages(args)
    except ValueError as exc:
        assert "forbidden" in str(exc)
    else:
        raise AssertionError("forbidden snapshot accepted")
