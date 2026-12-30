from dataclasses import replace
import json
from pathlib import Path
import numpy as np
import pytest
import torch
import yaml
from agrp import EnvironmentConfig
from agrp.cli import main
from agrp.experiment_config import ExperimentConfig, TrainingConfig, EvaluationConfig, ModelConfig
from agrp.experiments import run_experiment
from agrp.reporting.statistics import confidence_interval, paired_difference
from agrp.reporting.report import generate_report, read_experiment
from agrp.reporting.illustration import explanatory_case
from agrp.recording import load_trajectory, verify_trajectory


def tiny_config():
    return ExperimentConfig(profile="smoke", seeds=(4,), methods=("agrp", "q_learning", "dqn", "mcpg"),
                              environment=EnvironmentConfig(width=3, height=3, max_steps=8),
                              latent_dims=(2, 3), horizons=(1, 3), ablations=False,
                              training=TrainingConfig(interaction_steps=16, warmup_steps=4, batch_size=4,
                                                      replay_capacity=32, evaluation_interval=8),
                              evaluation=EvaluationConfig(episodes=2, diagnostic_episodes=1))


def test_confidence_uses_seed_units_and_missing_values():
    assert confidence_interval([None, np.nan])["n"] == 0
    assert confidence_interval([.5])["ci_low"] is None
    result = confidence_interval([1., 2., 3.])
    assert result["n"] == 3 and result["mean"] == 2 and result["std"] == 1
    paired = paired_difference({1: 5, 2: 6, 3: None}, {1: 2, 2: 3, 4: 90})
    assert paired["n"] == 2 and paired["mean"] == 3 and paired["std"] == 0


def test_full_experiment_reuses_frozen_models_and_regenerates_all_figures(tmp_path):
    root = tmp_path / "experiment"
    run_experiment(tiny_config(), root)
    manifest, final, curves = read_experiment(root)
    assert manifest["complete"]
    frozen = [r for r in manifest["runs"] if r["stage"] == "horizon_frozen"]
    assert len({r["path"] for r in frozen}) == 1
    assert {r["horizon"] for r in frozen} == {1, 3}
    assert final[final.stage == "comparison"].training_steps.tolist() == [16] * 4
    report = generate_report(root)
    assert report.exists()
    for number in range(1, 5):
        for extension in ("png", "pdf", "svg"):
            assert (root / f"figures/figure_{number}.{extension}").stat().st_size > 1000
    assert (root / "reports/table_2.csv").exists()
    assert (root / "reports/paired_differences.json").exists()
    summaries = list(root.rglob("summary.json"))
    original_times = {p: p.stat().st_mtime_ns for p in summaries}
    generate_report(root)
    assert original_times == {p: p.stat().st_mtime_ns for p in summaries}


def test_explanatory_case_reports_actual_simulated_times(tmp_path):
    summary, data = explanatory_case(tmp_path)
    assert summary["routes"]["short"]["steps"] == 9
    assert summary["routes"]["detour"]["steps"] == 5
    assert verify_trajectory(data["short"]) == 9
    assert verify_trajectory(data["detour"]) == 5


def test_cli_training_evaluation_and_learned_agent_demo(tmp_path, monkeypatch):
    config_file = tmp_path / "config.yaml"
    config_file.write_text(yaml.safe_dump(tiny_config().to_dict()), encoding="utf-8")
    main(["train", "--config", str(config_file), "--agent", "agrp", "--seed", "4", "--output", str(tmp_path / "train")])
    checkpoint, = (tmp_path / "train").rglob("model.pt")
    main(["evaluate", "--checkpoint", str(checkpoint), "--episodes", "2", "--output", str(tmp_path / "eval")])
    assert len(list((tmp_path / "eval").rglob("episodes.csv"))) == 1
    pygame = pytest.importorskip("pygame")
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    keys = iter([
        [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE, mod=0),
         pygame.event.Event(pygame.KEYDOWN, key=pygame.K_n, mod=0)],
        [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_DOWN, mod=0)],
        [pygame.event.Event(pygame.QUIT)],
    ])
    monkeypatch.setattr(pygame.event, "get", lambda: next(keys, [pygame.event.Event(pygame.QUIT)]))
    main(["demo", "--agent", "agrp", "--checkpoint", str(checkpoint), "--interval", "100", "--output", str(tmp_path / "demo")])
    recording, = (tmp_path / "demo").rglob("episode_000.json")
    data = load_trajectory(recording)
    assert verify_trajectory(data) == 2
    assert data["policy_decisions"][0]["source"] == "policy"
    assert data["policy_decisions"][1]["source"] == "manual"
    assert data["policy_decisions"][0]["diagnostics"]["search_nodes"] > 0


def test_historical_and_discount_configuration_validation():
    with pytest.raises(ValueError, match="discount"):
        replace(tiny_config(), training=TrainingConfig(gamma=.9))
    with pytest.raises(ValueError, match="exceeds"):
        ModelConfig(horizon=12)
