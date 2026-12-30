"""Continue selected baselines, then evaluate all methods on one saved scenario list."""
import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil
import time

import torch

from ..config import EnvironmentConfig
from ..envs.scenario import Scenario
from ..evaluation.evaluator import evaluate_agent, write_csv
from ..experiment_config import ExperimentConfig
from ..recording import runtime_metadata, write_json
from .checkpoints import load_checkpoint
from .continue_agrp import directory_hashes
from .trainer import train_agent

METHODS = ("agrp", "q_learning", "dqn", "mcpg")
CONTINUED = ("dqn", "mcpg")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def evaluate_frozen(source, output, config, entry, scenarios):
    """Copy the checkpoint byte-for-byte; write fresh evaluation and accounting."""
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(config.training.torch_threads)
    torch.use_deterministic_algorithms(True)
    agent, checkpoint = load_checkpoint(source / "model.pt", device=config.training.device)
    started = time.perf_counter()
    steps = checkpoint["training_steps"]
    horizon = entry["horizon"]
    label = f"step_{steps:07d}" + (f"_h{horizon}" if horizon is not None else "")
    _, metrics, diagnostics = evaluate_agent(
        agent, scenarios, output_dir=output / "evaluation" / label,
        horizon=horizon, diagnostic_episodes=config.evaluation.diagnostic_episodes)
    elapsed = time.perf_counter() - started
    row = {"training_steps": steps, "updates": agent.updates, "horizon": horizon,
           "evaluation_dir": f"evaluation/{label}", **metrics}
    row.update({key: value for key, value in diagnostics.items() if not isinstance(value, list)})
    write_csv(output / "evaluation_curve.csv", [row])
    summary = {**read_json(source / "summary.json"), "training_steps": steps,
               "previous_training_steps": steps, "session_interaction_steps": 0,
               "session_completed_episodes": 0, "updates": agent.updates,
               "parameter_count": agent.parameter_count,
               "trainable_parameter_count": agent.trainable_parameter_count,
               "evaluation_episodes": len(scenarios), "evaluation_seconds": elapsed,
               "total_seconds": elapsed, "mcpg_discarded_partial_transitions": 0}
    write_json(output / "summary.json", summary)
    write_json(output / "config.json", config.to_dict())
    write_json(output / "scenarios.json", [s.to_dict() for s in scenarios])
    write_json(output / "metadata.json", {
        **runtime_metadata(), "method": entry["method"], "training_seed": entry["training_seed"],
        "operation": "evaluation_only", "source_checkpoint": str(source / "model.pt"),
        "source_sha256": hashlib.sha256((source / "model.pt").read_bytes()).hexdigest(),
        "checkpoint_copy": "Byte-identical; no training or checkpoint serialization"})
    shutil.copy2(source / "model.pt", output / "model.pt")
    print(f"[{entry['method']} seed={entry['training_seed']}] unchanged steps={steps} "
          f"success={metrics['success_rate']:.1%}", flush=True)


def continue_baselines(source_dir, output_dir, *, scenarios_path, target_steps=3000,
                       expected_episodes=200, q_learning_target_steps=None):
    source, output = Path(source_dir).resolve(), Path(output_dir).resolve()
    scenario_file = Path(scenarios_path).resolve()
    original = read_json(source / "manifest.json")
    if original.get("format") != "agrp_experiment_v1" or not original.get("complete"):
        raise ValueError("A complete source experiment is required")
    if type(target_steps) is not int or target_steps < 1:
        raise ValueError("target_steps must be a positive cumulative interaction budget")
    targets = {method: target_steps for method in CONTINUED}
    if q_learning_target_steps is not None:
        if type(q_learning_target_steps) is not int or q_learning_target_steps < 1:
            raise ValueError("q_learning_target_steps must be a positive cumulative interaction budget")
        targets["q_learning"] = q_learning_target_steps
    scenario_data = read_json(scenario_file)
    scenarios = [Scenario(**s) for s in scenario_data]
    if not scenarios or len(scenarios) != expected_episodes:
        raise ValueError("Saved scenario count differs from the requested evaluation count")
    seeds = tuple(original["config"]["seeds"])
    entries = [e for e in original["runs"] if e["stage"] == "comparison"]
    keys = [(e["training_seed"], e["method"]) for e in entries]
    expected = {(seed, method) for seed in seeds for method in METHODS}
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError("Exactly one checkpoint per method and training seed is required")
    entries.sort(key=lambda e: (e["training_seed"], METHODS.index(e["method"])))
    prepared, common_environment = [], None
    # Validate all sources before creating any training runs.
    for entry in entries:
        directory = (source / entry["path"]).resolve()
        cfg = ExperimentConfig.from_dict(read_json(directory / "config.json"))
        checkpoint = torch.load(directory / "model.pt", map_location="cpu", weights_only=True)
        if (checkpoint.get("format") != "agrp_checkpoint_v1" or checkpoint["method"] != entry["method"]
                or checkpoint["seed"] != entry["training_seed"]):
            raise ValueError("Source checkpoint does not match the manifest")
        if (EnvironmentConfig.from_dict(checkpoint["environment"]) != cfg.environment
                or checkpoint["model_config"] != cfg.to_dict()["model"]
                or checkpoint["training_config"] != cfg.to_dict()["training"]):
            raise ValueError("Source checkpoint and source configuration differ")
        if common_environment is not None and cfg.environment != common_environment:
            raise ValueError("All methods must share the same environment and step cap")
        common_environment = cfg.environment
        if read_json(directory / "summary.json")["training_steps"] != checkpoint["training_steps"]:
            raise ValueError("Source summary and checkpoint budgets differ")
        cfg = replace(cfg, evaluation=replace(cfg.evaluation, episodes=len(scenarios)))
        if entry["method"] in targets:
            extra = targets[entry["method"]] - checkpoint["training_steps"]
            if extra <= 0 or cfg.training.episodes is not None or cfg.profile == "historical":
                raise ValueError("Continuation requires a larger cumulative interaction budget")
            cfg = replace(cfg, training=replace(cfg.training, interaction_steps=extra,
                                               evaluation_interval=extra))
        prepared.append((entry, directory, cfg))
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError("Output directory must be empty")
    hashes = {entry["path"]: directory_hashes(directory) for entry, directory, _ in prepared}
    write_json(output / "source_hashes.json", hashes)
    write_json(output / "scenarios.json", scenario_data)
    manifest = {"format": "agrp_experiment_v1", "mode": "comparison", "profile": original["profile"],
                "config": {**original["config"], "evaluation": {
                    **original["config"]["evaluation"], "episodes": len(scenarios)}},
                "metadata": runtime_metadata(), "complete": False,
                "source_experiment": str(source),
                "comparison_protocol": "continued_baselines_shared_evaluation",
                "protocol": {"continued_methods": list(targets), "target_training_steps": target_steps,
                             "target_training_steps_by_method": targets,
                             "frozen_methods": [method for method in METHODS if method not in targets],
                             "scenarios_source": str(scenario_file),
                             "scenarios_sha256": hashlib.sha256(scenario_file.read_bytes()).hexdigest(),
                             "evaluation_episodes_per_seed": len(scenarios),
                             "evaluation_policy": "greedy; epsilon=0; no learning",
                             "configuration": "Per-run config.json is authoritative; source settings retained except session budget and evaluation logging"},
                "runs": []}
    write_json(output / "manifest.json", manifest)
    for entry, directory, cfg in prepared:
        path = f"comparison/{entry['method']}_seed{entry['training_seed']}"
        if entry["method"] in targets:
            train_agent(cfg, entry["method"], entry["training_seed"], output / path,
                        scenarios=scenarios, initial_checkpoint=directory / "model.pt",
                        preserve_schedule=True)
        else:
            evaluate_frozen(directory, output / path, cfg, entry, scenarios)
        manifest["runs"].append({**entry, "path": path})
        write_json(output / "manifest.json", manifest)
    after = {entry["path"]: directory_hashes(directory) for entry, directory, _ in prepared}
    checks = []
    for entry in manifest["runs"]:
        directory = output / entry["path"]
        with (directory / "evaluation_curve.csv").open(encoding="utf-8-sig", newline="") as stream:
            row = list(csv.DictReader(stream))[-1]
        evaluation = directory / row["evaluation_dir"]
        with (evaluation / "episodes.csv").open(encoding="utf-8-sig", newline="") as stream:
            episodes = list(csv.DictReader(stream))
        checks.append({"method": entry["method"], "training_seed": entry["training_seed"],
                       "identical_scenarios": read_json(evaluation / "scenarios.json") == scenario_data,
                       "episodes": len(episodes)})
    verification = {"all_source_files_unchanged": hashes == after,
                    "checked_files": sum(len(v) for v in hashes.values()), "evaluations": checks,
                    "all_scenarios_identical": all(c["identical_scenarios"] for c in checks),
                    "all_episode_counts_correct": all(c["episodes"] == len(scenarios) for c in checks)}
    write_json(output / "verification.json", verification)
    if not all(verification[key] for key in ("all_source_files_unchanged", "all_scenarios_identical",
                                             "all_episode_counts_correct")):
        raise RuntimeError("Source preservation or shared evaluation verification failed")
    manifest["complete"] = True
    write_json(output / "manifest.json", manifest)
    return output
