"""Single-process online training with explicit interaction and update accounting."""
from dataclasses import replace
import json
from pathlib import Path
import time
import numpy as np
import torch
from ..agents.factory import make_agent
from ..agents.heuristics import GreedyAgent
from ..envs.traffic_env import TrafficEnv
from ..evaluation.evaluator import evaluate_agent, make_scenarios, write_csv
from ..recording import runtime_metadata, write_json
from .checkpoints import save_checkpoint
from .replay_buffer import Transition
from dataclasses import asdict
import hashlib


def profile_for_method(config, method):
    if config.profile != "historical":
        return config
    episodes = {"q_learning": 1200, "dqn": 900, "mcpg": 900, "agrp": 600}
    if method not in episodes:
        return config
    environment = replace(config.environment, max_steps=100 if method == "agrp" else 150)
    training = replace(config.training, episodes=episodes[method])
    return replace(config, environment=environment, training=training)


def train_agent(config, method, seed, output_dir, *, scenarios=None, evaluation_horizons=None,
                initial_checkpoint=None, save_experience=False, preserve_schedule=False):
    if preserve_schedule and initial_checkpoint is None:
        raise ValueError("Preserving a training schedule requires an initial checkpoint")
    config = profile_for_method(config, method)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(config.training.torch_threads)
    torch.use_deterministic_algorithms(True)
    agent = make_agent(method, config.environment, config.model, config.training, seed)
    previous_steps, previous_episodes, previous_seconds, previous_warmup = 0, 0, 0.0, 0
    continuation = None
    if initial_checkpoint is not None:
        if method not in ("agrp", "dqn", "mcpg", "q_learning"):
            raise ValueError("Checkpoint continuation supports AGRP, DQN, MCPG and Q-Learning")
        source = Path(initial_checkpoint).resolve()
        saved = torch.load(source, map_location=config.training.device, weights_only=True)
        if (saved.get("format") != "agrp_checkpoint_v1" or saved["method"] != method
                or saved["seed"] != seed):
            raise ValueError("Checkpoint method/seed does not match this training run")
        from ..config import EnvironmentConfig
        if (EnvironmentConfig.from_dict(saved["environment"]) != config.environment
                or saved["model_config"] != asdict(config.model)):
            raise ValueError("Continuation requires the same environment and model architecture")
        agent.restore_state(saved["state"])
        if hasattr(agent, "optimizer"):
            for group in agent.optimizer.param_groups:
                group["lr"] = config.training.learning_rate
        previous_steps = saved["training_steps"]
        prior_summary = saved["metadata"].get("training_progress", {})
        if (source.parent / "summary.json").exists():
            candidate = json.loads((source.parent / "summary.json").read_text(encoding="utf-8"))
            if candidate.get("training_steps") == previous_steps:
                prior_summary = candidate
        previous_episodes = prior_summary.get("training_episodes", 0)
        previous_seconds = prior_summary.get("training_seconds", 0.0)
        previous_warmup = prior_summary.get("warmup_steps", 0)
        continuation = {"checkpoint": str(source), "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                        "previous_training_steps": previous_steps, "previous_updates": agent.updates,
                        "restored": {"agrp": ["encoder", "action_matrices", "reward_model"],
                                     "dqn": ["q_network", "target_network"],
                                     "mcpg": ["policy_network"], "q_learning": ["q_table"]}[method]
                                    + (["optimizer"] if hasattr(agent, "optimizer") else [])
                                    + ["agent_rng", "updates"],
                        "replay": ("Recollected; source checkpoint has no replay buffer" if hasattr(agent, "buffer")
                                   else "Not applicable: on-policy episode collection" if agent.on_policy
                                   else "Not applicable: tabular online updates"),
                        "environment": "New task stream; source has no in-flight environment",
                        "preserve_schedule": preserve_schedule}
    task_seed = seed if continuation is None else seed + previous_steps + 1000000
    if continuation is not None and hasattr(agent, "buffer"):
        agent.buffer.rng = np.random.default_rng(task_seed + 1)
    schedule_offset = previous_steps if preserve_schedule else 0
    schedule_length = (config.training.episodes * config.environment.max_steps
                       if config.training.episodes is not None else config.training.interaction_steps)
    if preserve_schedule:
        prior_schedule = saved["metadata"].get("training_schedule", {})
        prior_training = saved["training_config"]
        schedule_length = prior_schedule.get("decay_steps", (
            prior_training["episodes"] * config.environment.max_steps
            if prior_training["episodes"] is not None else prior_training["interaction_steps"]))
    session_warmup = max(0, config.training.warmup_steps - schedule_offset)
    env = TrafficEnv(config.environment)
    scenarios = scenarios or make_scenarios(config.environment, config.evaluation.episodes, config.evaluation.scenario_seed)
    horizons = tuple(sorted(set(evaluation_horizons or [config.model.horizon]))) if method == "agrp" else (None,)
    if method == "agrp" and config.model.horizon not in horizons:
        horizons = tuple(sorted((*horizons, config.model.horizon)))
    write_json(output / "config.json", config.to_dict())
    write_json(output / "scenarios.json", [s.to_dict() for s in scenarios])
    metadata = {**runtime_metadata(), "method": method, "training_seed": seed, "profile": config.profile,
                "torch": str(torch.__version__), "device": str(config.training.device),
                "evaluation_horizons": horizons,
                "warmup_policy": "on_policy_softmax" if agent.on_policy else "random_plus_optional_local_greedy",
                "warmup_included_in_budget": True,
                "checkpoint_selection": "last budgeted update; no best-test-model selection"}
    metadata.update(task_stream_seed=task_seed, continuation=continuation)
    metadata["training_schedule"] = {"decay_steps": schedule_length, "step_offset": schedule_offset,
                                     "session_warmup_steps": session_warmup,
                                     "epsilon_start": config.training.epsilon_start,
                                     "epsilon_end": config.training.epsilon_end}
    write_json(output / "metadata.json", metadata)
    warm_rng = np.random.default_rng(task_seed + 12345)
    warm_greedy = GreedyAgent(config.environment, config.model, config.training, seed + 54321)
    observation, info = env.reset(seed=task_seed)
    episode, steps, completed = 0, 0, 0
    losses, episode_rows, evaluation_rows = [], [], []
    evaluation_seconds = 0.0
    learned_method = method in ("agrp", "dqn", "mcpg", "q_learning")
    training_limit = config.training.interaction_steps if learned_method else 0
    started = time.perf_counter()
    training_scenarios = [dict(episode=previous_episodes, **env.scenario.to_dict())]

    def progress_metadata():
        return {**metadata, "training_progress": {
            "training_steps": previous_steps + steps, "training_episodes": previous_episodes + completed,
            "training_seconds": previous_seconds + time.perf_counter() - started - evaluation_seconds,
            "warmup_steps": previous_warmup + min(steps, session_warmup)}}

    def evaluate_and_save():
        nonlocal evaluation_seconds
        tick = time.perf_counter()
        total_steps = previous_steps + steps
        save_checkpoint(output / "checkpoints" / f"step_{total_steps:07d}.pt", agent, training_steps=total_steps, metadata=progress_metadata())
        for horizon in horizons:
            label = f"step_{total_steps:07d}" + (f"_h{horizon}" if horizon is not None else "")
            _, summary, diagnostics = evaluate_agent(agent, scenarios, output_dir=output / "evaluation" / label,
                                                     horizon=horizon, diagnostic_episodes=config.evaluation.diagnostic_episodes)
            row = {"training_steps": total_steps, "updates": agent.updates, "horizon": horizon,
                   "evaluation_dir": f"evaluation/{label}", **summary}
            row.update({k: v for k, v in diagnostics.items() if not isinstance(v, list)})
            evaluation_rows.append(row)
        write_csv(output / "evaluation_curve.csv", evaluation_rows)
        write_csv(output / "training_losses.csv", losses)
        write_csv(output / "training_episodes.csv", episode_rows)
        evaluation_seconds += time.perf_counter() - tick
        latest = next(r for r in reversed(evaluation_rows) if r["horizon"] in (None, config.model.horizon))
        print(f"[{method} seed={seed}] steps={total_steps} updates={agent.updates} success={latest['success_rate']:.1%}", flush=True)

    def budget_remaining():
        return (completed < config.training.episodes if learned_method and config.training.episodes is not None
                else steps < training_limit)

    try:
        while budget_remaining():
            mask = info["action_mask"].copy()
            if not agent.on_policy and steps < session_warmup:
                if warm_rng.random() < config.training.warmup_greedy_fraction:
                    action = warm_greedy.act(observation, mask)
                else:
                    action = int(warm_rng.choice(np.flatnonzero(mask)))
            else:
                fraction = min(1.0, max(0, schedule_offset + steps - config.training.warmup_steps) /
                               max(1, schedule_length - config.training.warmup_steps))
                epsilon = config.training.epsilon_start + fraction * (config.training.epsilon_end - config.training.epsilon_start)
                action = agent.act(observation, mask, explore=epsilon, training=True)
            next_observation, reward, terminated, truncated, next_info = env.step(action)
            transition = Transition(observation.copy(), action, reward, next_observation.copy(), terminated,
                                    truncated, mask, next_info["action_mask"].copy())
            result = agent.observe(transition)
            steps += 1
            if result:
                losses.append({"training_steps": previous_steps + steps, "updates": agent.updates, **result})
            if steps >= session_warmup and (schedule_offset + steps) % config.training.train_every == 0:
                for _ in range(config.training.updates_per_step):
                    result = agent.update()
                    if result:
                        losses.append({"training_steps": previous_steps + steps, "updates": agent.updates, **result})
            observation, info = next_observation, next_info
            if terminated or truncated:
                episode_rows.append({"episode": previous_episodes + episode, "training_steps": previous_steps + steps, "steps": env.elapsed_steps,
                                     "success": terminated, "truncated": truncated, "budget_cut": False,
                                     "total_reward": env.total_reward, **env.stats})
                completed += 1
                episode += 1
                if budget_remaining():
                    observation, info = env.reset()  # continue seeded task stream
                    training_scenarios.append(dict(episode=previous_episodes + episode, **env.scenario.to_dict()))
            if steps % config.training.evaluation_interval == 0:
                evaluate_and_save()
        if learned_method and not (env.terminated or env.truncated) and env.elapsed_steps:
            episode_rows.append({"episode": previous_episodes + episode, "training_steps": previous_steps + steps, "steps": env.elapsed_steps,
                                 "success": False, "truncated": False, "budget_cut": True,
                                 "total_reward": env.total_reward, **env.stats})
        discarded = agent.finish_budget()
        if not evaluation_rows or evaluation_rows[-1]["training_steps"] != previous_steps + steps:
            evaluate_and_save()
        save_checkpoint(output / "model.pt", agent, training_steps=previous_steps + steps, metadata=progress_metadata())
        if save_experience and hasattr(agent, "buffer"):
            buffer = agent.buffer
            np.savez_compressed(output / "experience.npz", observation=buffer.observations[:buffer.size],
                                next_observation=buffer.next_observations[:buffer.size], action=buffer.actions[:buffer.size],
                                reward=buffer.rewards[:buffer.size], terminated=buffer.terminated[:buffer.size],
                                truncated=buffer.truncated[:buffer.size], next_mask=buffer.next_masks[:buffer.size],
                                position=buffer.position, size=buffer.size)
            write_json(output / "experience_metadata.json", {
                "layout": "Ring buffer in physical array order; position is next write slot",
                "capacity": buffer.capacity, "size": buffer.size,
                "sample_rng": buffer.rng.bit_generator.state,
                "includes_evaluation": False, "training_steps_this_session": steps})
        wall = time.perf_counter() - started
        summary = {"method": method, "training_seed": seed, "training_steps": previous_steps + steps,
                   "session_interaction_steps": steps, "previous_training_steps": previous_steps,
                   "warmup_steps": previous_warmup + min(steps, session_warmup),
                   "training_episodes": previous_episodes + completed, "session_completed_episodes": completed,
                   "updates": agent.updates, "parameter_count": agent.parameter_count,
                   "trainable_parameter_count": agent.trainable_parameter_count,
                   "step_limit": config.environment.max_steps, "evaluation_episodes": len(scenarios),
                   "training_seconds": previous_seconds + wall - evaluation_seconds, "evaluation_seconds": evaluation_seconds,
                   "total_seconds": wall, "mcpg_discarded_partial_transitions": discarded,
                   "budget_kind": "episodes" if config.training.episodes is not None else "interactions"}
        if hasattr(agent, "table_statistics"):
            summary.update(agent.table_statistics())
        write_json(output / "summary.json", summary)
        write_json(output / "training_scenarios.json", training_scenarios)
        write_csv(output / "training_episodes.csv", episode_rows)
        write_csv(output / "training_losses.csv", losses)
        return agent, summary
    except BaseException as exc:
        write_json(output / "interrupted.json", {"exception": type(exc).__name__, "message": str(exc), "training_steps": previous_steps + steps})
        write_json(output / "training_scenarios.json", training_scenarios)
        write_csv(output / "training_episodes.csv", episode_rows)
        write_csv(output / "training_losses.csv", losses)
        raise
    finally:
        env.close()
