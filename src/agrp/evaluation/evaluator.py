import copy
import csv
from pathlib import Path
import time
import numpy as np
import torch
from ..envs.scenario import Scenario
from ..envs.traffic_env import TrafficEnv
from ..recording import TrajectoryRecorder, write_json


def make_scenarios(environment, episodes, seed):
    rng = np.random.default_rng(seed)
    return [Scenario.sample(rng, environment.width, environment.height) for _ in range(episodes)]


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    successes = [row["steps"] for row in rows if row["success"]]
    steps = sum(r["steps"] for r in rows)
    return {"episodes": len(rows), "success_rate": len(successes) / len(rows),
            "mean_success_steps": float(np.mean(successes)) if successes else None,
            "mean_capped_steps": float(np.mean([r["steps"] for r in rows])),
            "mean_reward": float(np.mean([r["total_reward"] for r in rows])),
            "decision_time_ms": sum(r["decision_total_ms"] for r in rows) / steps,
            "search_nodes_per_decision": sum(r["search_nodes"] for r in rows) / steps,
            "planner_tensor_bytes_peak": max(r["planner_tensor_bytes_peak"] for r in rows),
            "test_state_coverage": sum(r["seen_states"] for r in rows) / steps
                                   if rows[0]["method"] == "q_learning" else None}


@torch.inference_mode()
def model_diagnostics(agent, rollouts):
    if agent.method != "agrp" or not rollouts:
        return {}
    model, device = agent.model, agent.device
    observations = torch.as_tensor(np.concatenate([r["observations"] for r in rollouts]), dtype=torch.float32, device=device)
    encoded = model.encoder(observations)
    result = {"latent_variance": float(encoded.var(0, unbiased=False).mean()),
              "latent_norm": float(encoded.norm(dim=-1).mean())}
    errors = {k: [] for k in (1, 3, 5, 7)}
    norms = {k: [] for k in errors}
    reward_errors, action_differences = [], []
    for rollout in rollouts:
        obs = torch.as_tensor(np.asarray(rollout["observations"]), dtype=torch.float32, device=device)
        target = model.encoder(obs)
        latent = target[:1]
        branches = model.transition(latent.repeat(4, 1), torch.arange(4, device=device))
        action_differences.append(float(branches.var(0, unbiased=False).mean()))
        for i, action in enumerate(rollout["actions"]):
            action = torch.tensor([action], device=device)
            predicted = model.transition(latent, action)
            estimate = model.reward(latent, action, predicted)
            reward_errors.append(abs(float(estimate) - rollout["rewards"][i]))
            latent = predicted
            if i + 1 in errors:
                errors[i + 1].append(float((latent[0] - target[i + 1]).abs().mean()))
                norms[i + 1].append(float(latent.norm()))
    result["rollout_reward_mae"] = float(np.mean(reward_errors)) if reward_errors else None
    result["action_prediction_variance"] = float(np.mean(action_differences))
    for horizon in errors:
        result[f"rollout_l1_h{horizon}"] = float(np.mean(errors[horizon])) if errors[horizon] else None
        result[f"rollout_norm_h{horizon}"] = float(np.mean(norms[horizon])) if norms[horizon] else None
        result[f"rollout_samples_h{horizon}"] = len(errors[horizon])
    if hasattr(model.transition, "matrices"):
        singular = torch.linalg.svdvals(model.transition.matrices)
        result["matrix_singular_values"] = singular.cpu().tolist()
        result["matrix_sv_min"], result["matrix_sv_max"] = float(singular.min()), float(singular.max())
    result["low_variance_warning"] = result["latent_variance"] < 1e-4
    return result


def evaluate_agent(agent, scenarios, *, output_dir=None, horizon=None, diagnostic_episodes=12):
    """Does not call observe/update or alter exploration RNG. Snapshot use is audit-only."""
    if not scenarios:
        raise ValueError("Evaluation requires at least one scenario")
    scenarios = [Scenario(**s) if isinstance(s, dict) else s for s in scenarios]
    rng_state = copy.deepcopy(agent.rng.bit_generator.state)
    previous_diagnostics = copy.deepcopy(agent.last_diagnostics)
    model = getattr(agent, "model", None)
    was_training = model.training if model is not None else None
    previous_horizon = getattr(agent, "horizon", None)
    if horizon is not None:
        if agent.method != "agrp":
            raise ValueError("A planning horizon override requires AGRP")
        agent.horizon = horizon
    if model is not None:
        model.eval()
    env = TrafficEnv(agent.environment)
    rows, rollouts = [], []
    try:
        for index, scenario in enumerate(scenarios):
            agent.rng = np.random.default_rng(agent.seed + 900000 + index)
            observation, info = env.reset(options={"scenario": scenario})
            rollout = {"observations": [observation.copy()], "actions": [], "rewards": []}
            recorder = TrajectoryRecorder(env) if output_dir is not None and index == 0 else None
            if recorder:
                recorder.data["policy"] = {"method": agent.method, "training_seed": agent.seed,
                                           "horizon": getattr(agent, "horizon", None)}
                recorder.data["policy_decisions"] = []
            decision_total, search_nodes, tensor_peak, seen_states = 0.0, 0, 0, 0
            while not (env.terminated or env.truncated):
                if getattr(agent, "device", torch.device("cpu")).type == "cuda":
                    torch.cuda.synchronize(agent.device)
                start = time.perf_counter()
                action = agent.act(observation, info["action_mask"], explore=0.0, training=False)
                if getattr(agent, "device", torch.device("cpu")).type == "cuda":
                    torch.cuda.synchronize(agent.device)
                decision_total += (time.perf_counter() - start) * 1000
                diagnostics = agent.last_diagnostics
                search_nodes += diagnostics.get("search_nodes", 0)
                tensor_peak = max(tensor_peak, diagnostics.get("planner_tensor_bytes", 0))
                seen_states += int(diagnostics.get("seen_state", False))
                result = env.step(action)
                observation, reward, _, _, info = result
                if index < diagnostic_episodes and len(rollout["actions"]) < 7:
                    rollout["actions"].append(action)
                    rollout["rewards"].append(reward)
                    rollout["observations"].append(observation.copy())
                if recorder:
                    recorder.append(env, action, result)
                    recorder.data["policy_decisions"].append(copy.deepcopy(diagnostics))
            rows.append({"method": agent.method, "training_seed": agent.seed, "scenario_id": index,
                         "traffic_seed": scenario.traffic_seed, "signal_seed": scenario.signal_seed,
                         "start_x": scenario.start[0], "start_y": scenario.start[1],
                         "target_x": scenario.target[0], "target_y": scenario.target[1],
                         "success": env.terminated, "steps": env.elapsed_steps, "total_reward": env.total_reward,
                         "decision_total_ms": decision_total, "decision_time_ms": decision_total / env.elapsed_steps,
                         "search_nodes": search_nodes, "planner_tensor_bytes_peak": tensor_peak,
                         "seen_states": seen_states, **env.stats})
            if index < diagnostic_episodes:
                rollouts.append(rollout)
            if recorder:
                recorder.save(Path(output_dir) / "trajectory_000.json")
        summary = summarize(rows)
        diagnostics = model_diagnostics(agent, rollouts)
        if output_dir is not None:
            folder = Path(output_dir)
            write_csv(folder / "episodes.csv", rows)
            write_json(folder / "summary.json", summary)
            write_json(folder / "diagnostics.json", diagnostics)
            write_json(folder / "scenarios.json", [s.to_dict() for s in scenarios])
            write_json(folder / "diagnostic_rollouts.json", rollouts)
        return rows, summary, diagnostics
    finally:
        env.close()
        agent.rng.bit_generator.state = rng_state
        agent.last_diagnostics = previous_diagnostics
        if previous_horizon is not None:
            agent.horizon = previous_horizon
        if model is not None:
            model.train(was_training)
