from pathlib import Path
import sys


ROOT = Path(__file__).parents[1]
PLAN = (ROOT / "PLAN.md").read_text()


def test_plan_wires_post_refinement_artifact_to_lm_training():
    required = [
        "Phase 2.9: Profitable / High-Drawdown Refinement Handoff",
        "copied offline",
        "bybit_decisions.jsonl",
        "ingest_offline_labels.py",
        "prepare_jepa_training_data.sh",
        "integrate_jepa_labels.py",
        "validate_dataset.py",
        "train_models.sh",
        "standalone",
        "--refinements-source",
        "./scripts/prepare_jepa_training_data.sh",
        "python3 scripts/validate_dataset.py --data-dir ./data --strict",
        "./scripts/train_models.sh",
    ]
    for text in required:
        assert text in PLAN, f"missing wiring contract: {text}"


def test_plan_requires_profitable_high_drawdown_refinement_gates():
    required = [
        "positive full-window net return",
        "active staged drawdown contract",
        "exact candidate/parameter provenance",
        "doubled-cost",
        "strategy_snapshot.signal_time",
        "Labels must never be reconstructed from `entry_time`",
        "aggregate stats",
        "neural JEPA latents must cover exactly",
    ]
    for text in required:
        assert text in PLAN, f"missing refinement gate: {text}"


def test_plan_forbids_aggregate_and_live_sources():
    for text in (
        "backtest_stats.json",
        "backtest_result_metadata.json",
        "profitable_strategy_params",
        "jepa-randomized-*.json",
        "paper/live state",
        "paper/live, credential, or order/fill databases",
    ):
        assert text in PLAN


def test_existing_handoff_scripts_are_named_in_the_gate():
    for relative in (
        "scripts/run_bybit_label_export.sh",
        "scripts/prepare_jepa_training_data.sh",
        "scripts/integrate_jepa_labels.py",
        "scripts/validate_dataset.py",
        "scripts/train_models.sh",
    ):
        assert (ROOT / relative).is_file(), relative


def test_plan_keeps_scope_offline_only():
    assert "Paper trading, live exchange connectivity, live orders" in PLAN
    assert "Do not consume `backtest_stats.json`" in PLAN


def test_direct_entrypoints_enforce_offline_environment():
    train = (ROOT / "scripts" / "train_models.sh").read_text()
    for value in ("HF_HUB_OFFLINE=1", "TRANSFORMERS_OFFLINE=1", "CARGO_NET_OFFLINE=true"):
        assert value in train
    assert "unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy" in train
    sys.path.insert(0, str(ROOT / "scripts"))
    from offline_env import offline_environment
    env = offline_environment({"HTTP_PROXY": "http://proxy", "https_proxy": "http://proxy", "KEEP": "yes"})
    assert all(key not in env for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"))
    assert env["HF_HUB_OFFLINE"] == "1" and env["TRANSFORMERS_OFFLINE"] == "1" and env["CARGO_NET_OFFLINE"] == "true"
    assert env["KEEP"] == "yes"
