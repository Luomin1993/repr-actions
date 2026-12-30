from dataclasses import replace
import json
import numpy as np
import torch
import pytest
from agrp import EnvironmentConfig
from agrp.agents.factory import make_agent
from agrp.experiment_config import ExperimentConfig, TrainingConfig, EvaluationConfig
from agrp.experiments import run_experiment
from agrp.training.checkpoints import save_checkpoint, load_checkpoint
from agrp.training.trainer import train_agent
from agrp.training.continue_agrp import continue_comparison, directory_hashes


def config():
    return ExperimentConfig(profile="development", seeds=(42,), methods=("agrp", "q_learning"),
                              environment=EnvironmentConfig(width=3, height=3, max_steps=3),
                              latent_dims=(3,), horizons=(3,), ablations=False,
                              training=TrainingConfig(interaction_steps=6, warmup_steps=4, batch_size=2,
                                                      replay_capacity=16, evaluation_interval=6),
                              evaluation=EvaluationConfig(episodes=1, diagnostic_episodes=1))


def test_continuation_restores_parameters_optimizer_and_cumulative_budget(tmp_path):
    cfg = config()
    policy, first = train_agent(cfg, "agrp", 42, tmp_path / "first")
    old_state = {key: value.clone() for key, value in policy.model.state_dict().items()}
    optimizer_step = [float(value["step"]) for value in policy.optimizer.state.values()]
    # Warmup-only session: weights and optimizer state must stay exactly equal,
    # which catches accidental retraining-from-scratch pretending to resume.
    no_updates = replace(cfg, training=replace(cfg.training, interaction_steps=3, warmup_steps=9))
    resumed, summary = train_agent(no_updates, "agrp", 42, tmp_path / "second",
                                    initial_checkpoint=tmp_path / "first/model.pt", save_experience=True)
    assert summary["training_steps"] == 9 and summary["session_interaction_steps"] == 3
    assert summary["updates"] == first["updates"]
    for key, tensor in resumed.model.state_dict().items():
        torch.testing.assert_close(tensor, old_state[key], rtol=0, atol=0)
    assert [float(value["step"]) for value in resumed.optimizer.state.values()] == optimizer_step
    data = np.load(tmp_path / "second/experience.npz", allow_pickle=False)
    assert int(data["size"]) == 3 and data["observation"].shape == (3, 12)
    loaded, saved = load_checkpoint(tmp_path / "second/model.pt")
    assert saved["training_steps"] == 9
    trained, latest = train_agent(cfg, "agrp", 42, tmp_path / "third", initial_checkpoint=tmp_path / "second/model.pt")
    assert latest["training_steps"] == 15 and latest["updates"] > summary["updates"]
    assert any(not torch.equal(old_state[k], v) for k, v in trained.model.state_dict().items())


def test_comparison_reuses_unchanged_controls_and_original_name(tmp_path):
    cfg = config()
    run_experiment(cfg, tmp_path / "original", mode="comparison")
    controls = tmp_path / "original/comparison/q_learning_seed42"
    before = directory_hashes(controls)
    continue_comparison(cfg, tmp_path / "original", tmp_path / "latest")
    manifest = json.loads((tmp_path / "latest/manifest.json").read_text(encoding="utf-8"))
    assert manifest["complete"]
    assert [e["label"] for e in manifest["runs"]] == ["agrp", "q_learning"]
    assert directory_hashes(controls) == before
    summary = json.loads((tmp_path / "latest/comparison/agrp_seed42/summary.json").read_text(encoding="utf-8"))
    assert summary["training_steps"] == 12
    assert (tmp_path / "original/scenarios.json").read_bytes() == (tmp_path / "latest/scenarios.json").read_bytes()
    verification = json.loads((tmp_path / "latest/controls_verification.json").read_text(encoding="utf-8"))
    assert verification["all_files_unchanged"]
    from agrp.reporting.report import generate_report
    report = generate_report(tmp_path / "latest")
    assert "累计训练步数" in report.read_text(encoding="utf-8")
    assert (tmp_path / "latest/figures/agrp_training.png").exists()
    data = json.loads((tmp_path / "latest/reports/training_data_coverage.json").read_text(encoding="utf-8"))
    assert data[0]["stored_transitions"] == 6
    assert directory_hashes(controls) == before


def assert_state_equal(actual, expected):
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            assert_state_equal(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected):
            assert_state_equal(left, right)
    else:
        assert actual == expected


def test_dqn_continuation_preserves_online_target_and_optimizer(tmp_path):
    cfg = config()
    _, first = train_agent(cfg, "dqn", 42, tmp_path / "first")
    saved = torch.load(tmp_path / "first/model.pt", weights_only=True)
    assert saved["state"]["optimizer"]["state"]
    # The target is deliberately stale; restoring only the online model must fail this check.
    assert any(not torch.equal(v, saved["state"]["target"][k])
               for k, v in saved["state"]["model"].items())
    no_updates = replace(cfg, training=replace(cfg.training, interaction_steps=3, warmup_steps=9))
    resumed, summary = train_agent(no_updates, "dqn", 42, tmp_path / "second",
                                   initial_checkpoint=tmp_path / "first/model.pt")
    for component in ("model", "target", "optimizer"):
        assert_state_equal(resumed.export_state()[component], saved["state"][component])
    assert summary["training_steps"] == 9
    assert summary["updates"] == first["updates"]


@pytest.mark.parametrize("source_steps,extra_updates", [(6, 2), (7, 1)])
def test_dqn_continuation_keeps_epsilon_and_completed_warmup(tmp_path, monkeypatch, source_steps, extra_updates):
    from agrp.agents.neural import DQNAgent
    cfg = config()
    cfg = replace(cfg, training=replace(cfg.training, interaction_steps=source_steps, train_every=2))
    _, first = train_agent(cfg, "dqn", 42, tmp_path / "first")
    explorations = []
    original_act = DQNAgent.act

    def record_act(self, observation, mask, *, explore=0, training=False):
        if training:
            explorations.append(explore)
        return original_act(self, observation, mask, explore=explore, training=training)

    monkeypatch.setattr(DQNAgent, "act", record_act)
    cfg = replace(cfg, training=replace(cfg.training, interaction_steps=4))
    _, summary = train_agent(cfg, "dqn", 42, tmp_path / "second",
                             initial_checkpoint=tmp_path / "first/model.pt", preserve_schedule=True)
    assert explorations == pytest.approx([cfg.training.epsilon_end] * 4)
    assert summary["updates"] == first["updates"] + extra_updates
    assert summary["warmup_steps"] == first["warmup_steps"]
    assert summary["training_steps"] == source_steps + 4


def test_mcpg_continuation_restores_state_then_updates(tmp_path, monkeypatch):
    from agrp.agents.neural import MCPGAgent
    cfg = config()
    _, first = train_agent(cfg, "mcpg", 42, tmp_path / "first")
    saved = torch.load(tmp_path / "first/model.pt", weights_only=True)
    original_restore = MCPGAgent.restore_state
    restored = []

    def check_restore(self, state):
        original_restore(self, state)
        assert_state_equal(self.export_state(), saved["state"])
        restored.append(True)

    monkeypatch.setattr(MCPGAgent, "restore_state", check_restore)
    resumed, summary = train_agent(cfg, "mcpg", 42, tmp_path / "second",
                                   initial_checkpoint=tmp_path / "first/model.pt", preserve_schedule=True)
    assert restored == [True]
    assert not hasattr(resumed, "buffer") and resumed.episode == []
    assert summary["training_steps"] == 12
    assert summary["updates"] == first["updates"] + summary["session_completed_episodes"]
    assert summary["updates"] > first["updates"]


def test_q_learning_continuation_restores_table_rng_and_updates(tmp_path, monkeypatch):
    from agrp.agents.q_learning import QLearningAgent
    cfg = config()
    _, first = train_agent(cfg, "q_learning", 42, tmp_path / "first")
    saved = torch.load(tmp_path / "first/model.pt", weights_only=True)
    assert saved["state"]["table"]
    original_restore, original_act = QLearningAgent.restore_state, QLearningAgent.act
    restored, explorations = [], []

    def check_restore(self, state):
        original_restore(self, state)
        assert_state_equal(self.export_state(), saved["state"])
        restored.append(True)

    def record_act(self, observation, mask, *, explore=0, training=False):
        if training:
            explorations.append(explore)
        return original_act(self, observation, mask, explore=explore, training=training)

    monkeypatch.setattr(QLearningAgent, "restore_state", check_restore)
    monkeypatch.setattr(QLearningAgent, "act", record_act)
    cfg = replace(cfg, training=replace(cfg.training, interaction_steps=3))
    resumed, summary = train_agent(cfg, "q_learning", 42, tmp_path / "second",
                                   initial_checkpoint=tmp_path / "first/model.pt", preserve_schedule=True)
    assert restored == [True]
    assert set(saved["state"]["table"]) <= set(resumed.table)
    assert summary["training_steps"] == 9 and summary["updates"] == first["updates"] + 3
    assert summary["warmup_steps"] == first["warmup_steps"]
    assert explorations == pytest.approx([cfg.training.epsilon_end] * 3)
    metadata = json.loads((tmp_path / "second/metadata.json").read_text(encoding="utf-8"))
    assert metadata["continuation"]["restored"] == ["q_table", "agent_rng", "updates"]


@pytest.mark.parametrize("q_target", [None, 9])
def test_baseline_workflow_only_continues_requested_models_and_reevaluates_all(tmp_path, monkeypatch, q_target):
    import agrp.training.continue_baselines as workflow
    from agrp.reporting.report import generate_report, read_experiment
    cfg = replace(config(), methods=("agrp", "q_learning", "dqn", "mcpg"),
                  evaluation=EvaluationConfig(episodes=2, diagnostic_episodes=1))
    source, output = tmp_path / "source", tmp_path / "latest"
    run_experiment(cfg, source, mode="comparison")
    before = directory_hashes(source)
    called = []
    real_train = workflow.train_agent

    def recorded_train(cfg, method, *args, **kwargs):
        called.append(method)
        return real_train(cfg, method, *args, **kwargs)

    monkeypatch.setattr(workflow, "train_agent", recorded_train)
    with pytest.raises(ValueError, match="scenario count"):
        workflow.continue_baselines(source, output, scenarios_path=source / "scenarios.json",
                                    target_steps=12, expected_episodes=3)
    assert not output.exists()
    workflow.continue_baselines(source, output, scenarios_path=source / "scenarios.json",
                                target_steps=12, expected_episodes=2, q_learning_target_steps=q_target)
    assert called == (["dqn", "mcpg"] if q_target is None else ["q_learning", "dqn", "mcpg"])
    assert directory_hashes(source) == before
    manifest, final, curves = read_experiment(output)
    assert manifest["complete"] and len(curves) == 4
    for entry in manifest["runs"]:
        directory = output / entry["path"]
        _, saved = load_checkpoint(directory / "model.pt")
        targets = {"dqn": 12, "mcpg": 12}
        if q_target is not None:
            targets["q_learning"] = q_target
        resumed = entry["method"] in targets
        assert saved["training_steps"] == targets.get(entry["method"], 6)
        if not resumed:
            assert (directory / "model.pt").read_bytes() == (source / entry["path"] / "model.pt").read_bytes()
        else:
            old = json.loads((source / entry["path"] / "config.json").read_text(encoding="utf-8"))
            new = json.loads((directory / "config.json").read_text(encoding="utf-8"))
            for key, value in old["training"].items():
                if key not in ("interaction_steps", "evaluation_interval"):
                    assert new["training"][key] == value
    assert set(final.evaluation_episodes) == {2}
    verification = json.loads((output / "verification.json").read_text(encoding="utf-8"))
    assert verification["all_source_files_unchanged"]
    assert verification["all_scenarios_identical"] and verification["all_episode_counts_correct"]
    report = generate_report(output).read_text(encoding="utf-8")
    assert "DQN、MCPG 从现有检查点续训" in report
    assert (output / "figures/figure_3.png").exists()
    assert not (output / "figures/figure_4.png").exists()
    assert (output / "reports/previous_round_comparison.csv").exists()
    if q_target is not None:
        assert "Q-Learning 续训到累计 9 步" in report
        # A second continuation must inherit the latest checkpoints, keeping the original
        # epsilon-decay length rather than treating the last session's budget as a new schedule.
        output_hashes = directory_hashes(output)
        latest = tmp_path / "third"
        workflow.continue_baselines(output, latest, scenarios_path=output / "scenarios.json",
                                    target_steps=16, expected_episodes=2, q_learning_target_steps=12)
        assert directory_hashes(output) == output_hashes
        for method, previous, total in (("q_learning", 9, 12), ("dqn", 12, 16), ("mcpg", 12, 16)):
            folder = latest / f"comparison/{method}_seed42"
            summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
            metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
            assert summary["training_steps"] == total
            assert summary["previous_training_steps"] == previous
            assert summary["session_interaction_steps"] == total - previous
            assert metadata["training_schedule"]["decay_steps"] == 6
            assert metadata["training_schedule"]["session_warmup_steps"] == 0
