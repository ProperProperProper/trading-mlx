import json
import sqlite3
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import orchestrate_pipeline as op


def fixture(tmp_path):
    bars = tmp_path / "bars.sqlite3"; bars.write_bytes(b"bars")
    report = tmp_path / "report.json"; report.write_text("{}")
    latents = tmp_path / "latents.jsonl"; latents.write_text("{}\n")
    (tmp_path / "input.jsonl").write_text(json.dumps({"schema_version":"bybit-trading-mlx-decision-v1","decision_ts":1,"label":{"action":"HOLD"}})+"\n")
    (tmp_path / "ref.json").write_text(json.dumps({"candidate_id":"fixture","profit":1.0,"max_drawdown":0.1,"attribution":{"source":"fixture"},"strategy_spec_hash":"sha256:fixture","provenance":{"completed_candles_only":True,"next_candle_execution":True,"source_report_hash":"sha256:report","candle_data_hash":"sha256:bars"},"reward_metadata":{"objective":"profit_minus_lambda_max_drawdown","lambda":1.0,"profit":1.0,"max_drawdown":0.1,"reward":0.9}}))
    return bars, report, latents


def test_dry_run_is_dependency_ordered_and_does_not_write_state(tmp_path):
    bars, report, latents = fixture(tmp_path)
    args = type("Args", (), {"bars_snapshot": str(bars), "report": str(report), "latents": str(latents), "labels": str(tmp_path / "labels.jsonl"), "label_source": str(tmp_path / "input.jsonl"), "refinements_source": str(tmp_path / "ref.json"), "output_dir": str(tmp_path / "data"), "state": str(tmp_path / "state.json"), "train": False, "execute": False, "retries": 0, "retry_delay": 0.0})()
    result = op.run_pipeline(args, runner=lambda *a, **k: (_ for _ in ()).throw(AssertionError("dry-run executed")))
    assert [row["stage"] for row in result["stages"]] == ["labels", "prepare", "validate"]
    assert not Path(args.state).exists()


def test_capability_stage_is_wired_after_validation(tmp_path, monkeypatch):
    bars, report, latents = fixture(tmp_path)
    scripts = {}
    for name in op.OFFLINE_SCRIPTS:
        path = tmp_path / f"{name}.script"; path.write_text("x"); scripts[name] = path
    monkeypatch.setattr(op, "OFFLINE_SCRIPTS", scripts)
    values = {}
    for name in ("model_output", "baseline_output", "refined_output", "canonical_jepa", "strategy_labels", "metadata"):
        values[name] = tmp_path / f"{name}.jsonl"; values[name].write_text("{}\n")
    args = type("Args", (), {"bars_snapshot": str(bars), "report": str(report), "latents": str(latents), "labels": str(tmp_path / "labels.jsonl"), "label_source": str(tmp_path / "input.jsonl"), "refinements_source": str(tmp_path / "ref.json"), "output_dir": str(tmp_path / "data"), "state": str(tmp_path / "state.json"), "train": False, "execute": False, "retries": 0, "retry_delay": 0.0, "evaluation_dir": str(tmp_path / "evaluation"), **{name: str(path) for name, path in values.items()}})()
    result = op.run_pipeline(args, runner=lambda *a, **k: (_ for _ in ()).throw(AssertionError("dry-run executed")))
    assert [row["stage"] for row in result["stages"]][-1] == "capability_evaluation"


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
    args = type("Args", (), {"bars_snapshot": str(bars), "report": str(report), "latents": str(latents), "labels": str(labels), "label_source": str(tmp_path / "input.jsonl"), "refinements_source": str(tmp_path / "ref.json"), "output_dir": str(data), "state": str(tmp_path / "state.json"), "train": False, "execute": True, "retries": 0, "retry_delay": 0.0})()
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
    args = type("Args", (), {"bars_snapshot": str(bad), "report": str(report), "latents": str(latents), "labels": str(tmp_path / "labels"), "label_source": str(tmp_path / "input.jsonl"), "refinements_source": str(tmp_path / "ref.json"), "output_dir": str(tmp_path / "data"), "state": str(tmp_path / "state"), "train": False, "execute": False, "retries": 0, "retry_delay": 0.0})()
    try:
        op.build_stages(args)
    except ValueError as exc:
        assert "forbidden" in str(exc)
    else:
        raise AssertionError("forbidden snapshot accepted")


def test_orchestrator_scope_excludes_downstream_manual_stages():
    source = (Path(__file__).parents[1] / "scripts" / "orchestrate_pipeline.py").read_text()
    assert "evaluate_generated_outputs.py" not in source
    assert "recompile_local_model.py" not in source
    assert "dashboard.py" not in source


def test_documentation_matches_implemented_orchestrator_scope():
    root = Path(__file__).parents[1]
    readme = (root / "README.md").read_text()
    plan = (root / "PLAN.md").read_text()
    for document in (readme, plan):
        assert "separate" in document.lower()
        assert "Generated-output evaluation" in document or "generated-output evaluation" in document
        assert "recompilation" in document.lower()
        assert "dashboard" in document.lower()
    assert "Resume state is stored" in readme
    assert "Resume state is stored" in plan


def test_failed_stage_persists_failed_global_state(tmp_path, monkeypatch):
    bars, report, latents = fixture(tmp_path)
    scripts = {}
    for name in op.OFFLINE_SCRIPTS:
        path = tmp_path / f"{name}.script"; path.write_text("x"); scripts[name] = path
    monkeypatch.setattr(op, "OFFLINE_SCRIPTS", scripts)
    args = type("Args", (), {"bars_snapshot": str(bars), "report": str(report), "latents": str(latents), "labels": str(tmp_path / "labels.jsonl"), "label_source": str(tmp_path / "input.jsonl"), "refinements_source": str(tmp_path / "ref.json"), "output_dir": str(tmp_path / "data"), "state": str(tmp_path / "state.json"), "train": False, "execute": True, "retries": 0, "retry_delay": 0.0})()
    def fail(*_args, **_kwargs): raise subprocess.CalledProcessError(1, ["fixture"])
    try: op.run_pipeline(args, runner=fail)
    except RuntimeError: pass
    else: raise AssertionError("failed stage did not raise")
    state = json.loads(Path(args.state).read_text())
    assert state["status"] == "failed"
    assert state["next_action"] == "review_failed_stage"


def test_auto_explicit_copied_inputs_execute_without_neural_or_bot_workspace(tmp_path, monkeypatch):
    root = tmp_path / "trading-mlx"
    root.mkdir()
    monkeypatch.setattr(op, "ROOT", root)

    bars = tmp_path / "copied" / "bars.sqlite3"
    bars.parent.mkdir()
    with sqlite3.connect(bars) as db:
        db.execute("create table bars(symbol text, tf text, ts integer, o real, h real, l real, c real, v real)")
        db.execute("insert into bars values ('BTCUSDT', '1m', 0, 1, 2, 0.5, 1.5, 10)")
        db.commit()
    report = tmp_path / "copied" / "report.json"
    report.write_text("{\"offline\": true}\n")
    labels_source = tmp_path / "copied" / "labels.jsonl"
    labels_source.write_text(json.dumps({
        "schema_version": "bybit-trading-mlx-decision-v1",
        "decision_ts": 0,
        "label": {"action": "HOLD"},
    }) + "\n")
    refinements = tmp_path / "copied" / "refinements.json"
    refinements.write_text(json.dumps({"candidate_id":"auto","profit":1.0,"max_drawdown":0.1,"attribution":{"source":"fixture"},"strategy_spec_hash":"sha256:auto","provenance":{"completed_candles_only":True,"next_candle_execution":True,"source_report_hash":"sha256:report","candle_data_hash":"sha256:bars"},"reward_metadata":{"objective":"profit_minus_lambda_max_drawdown","lambda":1.0,"profit":1.0,"max_drawdown":0.1,"reward":0.9}}))
    latents = tmp_path / "copied" / "latents.jsonl"
    latents.write_text("{}\n")

    scripts = {}
    for name, original in op.OFFLINE_SCRIPTS.items():
        path = root / "scripts" / f"{name}.py"
        path.parent.mkdir(exist_ok=True)
        path.write_text("# offline test stub\n")
        scripts[name] = path
    monkeypatch.setattr(op, "OFFLINE_SCRIPTS", scripts)

    labels = tmp_path / "outputs" / "labels.jsonl"
    data = tmp_path / "outputs" / "data"
    state = tmp_path / "outputs" / "state.json"
    state.parent.mkdir()
    args = type("Args", (), {
        "auto": True, "execute": True, "bars_snapshot": str(bars),
        "report": str(report), "latents": str(latents),
        "label_source": str(labels_source), "refinements_source": str(refinements),
        "labels": str(labels), "output_dir": str(data), "state": str(state),
        "train": False, "retries": 0, "retry_delay": 0.0,
    })()

    calls = []
    def runner(command, **kwargs):
        calls.append(command)
        if command[0] == str(scripts["labels"]):
            labels.parent.mkdir(parents=True, exist_ok=True)
            labels.write_text(labels_source.read_text())
            Path(str(labels) + ".refinements.json").write_text(refinements.read_text())
        elif command[0] == str(scripts["prepare"]):
            data.mkdir(parents=True, exist_ok=True)
            for name in ("train.jsonl", "valid.jsonl", "test.jsonl", "manifest.json"):
                (data / name).write_text(name)

    result = op.run_pipeline(args, runner=runner)
    assert [item["stage"] for item in result["stages"]] == ["labels", "prepare", "validate"]
    assert all(str(scripts["neural"]) not in command for command in calls)
    assert ["--latents", str(latents)] == calls[1][calls[1].index("--latents"):calls[1].index("--latents") + 2]


def test_auto_mode_requires_copied_labels_and_refinements(tmp_path, monkeypatch):
    bars, report, latents = fixture(tmp_path)
    args = type("Args", (), {
        "auto": True, "execute": False, "bars_snapshot": str(bars),
        "report": str(report), "latents": str(latents),
        "label_source": None, "refinements_source": None,
    })()
    monkeypatch.delenv("TRADING_MLX_LABELS", raising=False)
    monkeypatch.delenv("TRADING_MLX_REFINEMENTS", raising=False)
    try:
        op.automatic_inputs(args)
    except ValueError as exc:
        assert "TRADING_MLX_LABELS" in str(exc)
    else:
        raise AssertionError("auto mode accepted missing copied labels/refinements")


def test_legacy_exporter_paths_are_rejected(tmp_path):
    legacy = tmp_path / "run_bybit_label_export.sh"
    legacy.write_text("#!/usr/bin/env bash\n")
    try:
        op.safe_input(legacy, "configured script")
    except ValueError as exc:
        assert "disabled legacy exporter" in str(exc)
    else:
        raise AssertionError("legacy exporter path was accepted")


def test_orchestrator_rejects_malformed_refinements(tmp_path):
    labels = tmp_path / "labels.jsonl"
    labels.write_text(json.dumps({"schema_version":"bybit-trading-mlx-decision-v1","decision_ts":1,"label":{"action":"HOLD"}}) + "\n")
    refinements = tmp_path / "refinements.json"
    refinements.write_text('{"not":"a candidate"}')
    try:
        op.validate_standalone_labels(labels, refinements)
    except ValueError as exc:
        assert "invalid standalone refinements" in str(exc)
    else:
        raise AssertionError("malformed refinements were accepted")


def test_file_lock_reclaims_dead_owner(tmp_path):
    lock_path = tmp_path / "pipeline.lock"
    lock_path.write_text(json.dumps({"pid":99999999,"created_at":0}) + "\n")
    with op.FileLock(lock_path):
        assert json.loads(lock_path.read_text())["pid"]
    assert not lock_path.exists()
