from dataclasses import replace
from itertools import product
import copy
import numpy as np
import pytest
import torch
from agrp import EnvironmentConfig, TrafficEnv
from agrp.agents.factory import make_agent
from agrp.agents.neural import discounted_targets
from agrp.experiment_config import ModelConfig, TrainingConfig, ExperimentConfig, EvaluationConfig
from agrp.models import AGRPModel
from agrp.planning import ExhaustivePlanner
from agrp.training.replay_buffer import ReplayBuffer, Transition
from agrp.training.checkpoints import load_checkpoint, save_checkpoint
from agrp.training.trainer import train_agent, profile_for_method
from agrp.evaluation.evaluator import evaluate_agent, make_scenarios


@pytest.fixture(autouse=True)
def small_thread_pool():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def agent(method="agrp", **training):
    return make_agent(method, EnvironmentConfig(max_steps=8), ModelConfig(),
                       TrainingConfig(batch_size=4, replay_capacity=64, **training), 17)


def transition(*, terminated=False, truncated=False):
    obs = np.array([.2, .4, .8, 1, 0, 1, 0, 0, 1, 0, 1, 0], dtype=np.float32)
    nxt = obs.copy()
    nxt[0] = .4
    return Transition(obs, 3, -1.0, nxt, terminated, truncated, np.ones(4, bool), np.ones(4, bool))


def test_action_matrices_apply_in_correct_order():
    model = AGRPModel(ModelConfig(latent_dim=2))
    with torch.no_grad():
        model.transition.matrices[1] = torch.tensor([[1., 2.], [0., 1.]])
        model.transition.matrices[2] = torch.tensor([[0., 1.], [1., 0.]])
    x = torch.tensor([[2., 3.]])
    predicted = model.transition(model.transition(x, torch.tensor([1])), torch.tensor([2]))
    torch.testing.assert_close(predicted[0], torch.tensor([3., 8.]))
    reverse = model.transition(model.transition(x, torch.tensor([2])), torch.tensor([1]))
    assert not torch.allclose(reverse, predicted)


def test_full_planner_matches_independent_sequence_enumeration():
    torch.manual_seed(3)
    model = AGRPModel(ModelConfig(latent_dim=2))
    observation = np.linspace(0, 1, 12, dtype=np.float32)
    mask = np.array([True, False, True, True])
    expected = []
    with torch.no_grad():
        for sequence in product(range(4), repeat=3):
            if not mask[sequence[0]]:
                continue
            latent = model.encoder(torch.tensor(observation)[None])
            score = 0.
            for depth, action in enumerate(sequence):
                a = torch.tensor([action])
                nxt = model.transition(latent, a)
                score += .95**depth * float(model.reward(latent, a, nxt))
                latent = nxt
            expected.append((score, sequence))
    best = max(expected, key=lambda pair: pair[0])
    result = ExhaustivePlanner().plan(model, observation, mask, 3)
    assert result.sequence == best[1]
    assert result.value == pytest.approx(best[0], abs=1e-6)
    assert result.nodes == 3 + 12 + 48 and result.leaves == 48
    assert result.tensor_bytes > 0
    with pytest.raises(ValueError, match="max_nodes"):
        ExhaustivePlanner(max_nodes=4).plan(model, observation, mask, 3)


def test_dynamics_target_branch_is_detached_and_losses_are_dimension_normalized():
    model = AGRPModel(ModelConfig())
    obs = torch.rand(6, 12, requires_grad=True)
    nxt = torch.rand(6, 12, requires_grad=True)
    loss, metrics = model.losses(obs, torch.tensor([0, 1, 2, 3, 0, 1]), torch.zeros(6), nxt)
    loss.backward()
    assert obs.grad is not None and nxt.grad is None
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert metrics["dynamics_loss"].ndim == 0


@pytest.mark.parametrize("variant", ["shared", "frozen", "mlp"])
def test_explicit_ablation_variants(variant):
    model = AGRPModel(ModelConfig(transition=variant))
    x = torch.randn(4, 3)
    output = model.transition(x, torch.arange(4))
    assert output.shape == (4, 3)
    if variant == "frozen":
        assert not model.transition.matrices.requires_grad
    if variant == "shared":
        outputs = model.transition(x[:1].repeat(4, 1), torch.arange(4))
        torch.testing.assert_close(outputs, outputs[:1].repeat(4, 1))


def test_bootstrap_terminal_versus_time_limit():
    rewards = torch.tensor([1., 1.])
    values = torch.tensor([10., 10.])
    target = discounted_targets(rewards, torch.tensor([True, False]), values, .95)
    torch.testing.assert_close(target, torch.tensor([1., 10.5]))
    q = agent("q_learning", q_learning_rate=1.)
    item = transition(truncated=True)
    q.table[q.key(item.next_observation)] = np.full(4, 10.)
    q.observe(item)
    assert q.table[q.key(item.observation)][3] == pytest.approx(8.5)
    q.observe(transition(terminated=True))
    assert q.table[q.key(item.observation)][3] == -1


def test_replay_copies_inputs_and_stores_both_done_flags():
    buffer = ReplayBuffer(4, 42)
    item = transition(truncated=True)
    buffer.add(item)
    item.observation[:] = 99
    batch = buffer.sample(1)
    assert batch["observation"].max() <= 1
    assert bool(batch["truncated"][0]) and not bool(batch["terminated"][0])


@pytest.mark.parametrize("method", ["agrp", "q_learning", "dqn", "mcpg"])
def test_agents_update_checkpoint_roundtrip_and_frozen_evaluation(method, tmp_path):
    policy = agent(method)
    for _ in range(4):
        policy.observe(transition(terminated=method == "mcpg"))
    policy.update()
    assert policy.updates > 0
    path = tmp_path / "model.pt"
    save_checkpoint(path, policy, training_steps=4)
    restored, metadata = load_checkpoint(path)
    assert metadata["training_steps"] == 4
    item = transition()
    for _ in range(5):
        assert policy.act(item.observation, item.action_mask) == restored.act(item.observation, item.action_mask)
    rng = copy.deepcopy(restored.rng.bit_generator.state)
    states = copy.deepcopy(restored.export_state())
    size = len(restored.buffer) if hasattr(restored, "buffer") else len(getattr(restored, "table", {}))
    scenarios = make_scenarios(restored.environment, 2, 42)
    rows, summary, _ = evaluate_agent(restored, scenarios)
    assert len(rows) == 2 and summary["mean_capped_steps"] <= 8
    assert restored.rng.bit_generator.state == rng
    assert size == (len(restored.buffer) if hasattr(restored, "buffer") else len(getattr(restored, "table", {})))
    if hasattr(restored, "model"):
        for name, tensor in restored.model.state_dict().items():
            torch.testing.assert_close(tensor, states["model"][name], rtol=0, atol=0)
    else:
        assert restored.table.keys() == states["table"].keys()


def test_dqn_target_network_is_frozen_until_scheduled_copy():
    policy = agent("dqn", target_update_interval=2)
    for _ in range(4):
        policy.observe(transition())
    before = copy.deepcopy(policy.target.state_dict())
    policy.update()
    for k, value in policy.target.state_dict().items():
        torch.testing.assert_close(value, before[k])
    policy.update()
    for k, value in policy.target.state_dict().items():
        torch.testing.assert_close(value, policy.model.state_dict()[k])


def test_mcpg_does_not_update_on_incomplete_budget_fragment():
    policy = agent("mcpg")
    policy.observe(transition())
    assert policy.updates == 0
    assert policy.finish_budget() == 1
    assert policy.updates == 0 and not policy.episode


def test_training_budget_includes_warmup_and_evaluation_is_separate(tmp_path):
    config = ExperimentConfig(seeds=(2,), environment=EnvironmentConfig(max_steps=8),
                              training=TrainingConfig(interaction_steps=20, warmup_steps=8, batch_size=4,
                                                      replay_capacity=40, evaluation_interval=10),
                              evaluation=EvaluationConfig(episodes=2, diagnostic_episodes=1))
    policy, result = train_agent(config, "agrp", 2, tmp_path / "run")
    assert result["training_steps"] == 20 and result["warmup_steps"] == 8
    assert len(policy.buffer) == 20
    assert result["updates"] == 13  # steps 8 through 20, inclusive
    assert (tmp_path / "run/evaluation_curve.csv").exists()
    historical = profile_for_method(replace(config, profile="historical"), "agrp")
    assert historical.training.episodes == 600 and historical.environment.max_steps == 100
