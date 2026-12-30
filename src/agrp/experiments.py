"""Comparison, dimension scans, frozen-model horizon scans, and explicit ablations."""
from dataclasses import replace
import json
from pathlib import Path
from .evaluation.evaluator import make_scenarios
from .recording import write_json, runtime_metadata
from .training.trainer import train_agent


def run_experiment(config, output_dir, *, mode="full"):
    if mode not in ("full", "comparison", "dimensions", "horizons", "online_horizons", "ablations"):
        raise ValueError("Unknown experiment mode")
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    if (root / "manifest.json").exists():
        raise FileExistsError("Refusing to overwrite an existing experiment manifest")
    scenarios = make_scenarios(config.environment, config.evaluation.episodes, config.evaluation.scenario_seed)
    write_json(root / "scenarios.json", [s.to_dict() for s in scenarios])
    manifest = {"format": "agrp_experiment_v1", "mode": mode, "profile": config.profile,
                "config": config.to_dict(), "metadata": runtime_metadata(), "complete": False, "runs": []}
    cache = {}

    def add(stage, method, seed, model, label, *, horizon=None):
        run_config = replace(config, model=model)
        key = json.dumps([method, seed, run_config.to_dict()], sort_keys=True)
        if key not in cache:
            relative = f"{stage}/{label}_seed{seed}"
            evaluated_horizons = (config.horizons if method == "agrp" and model == config.model
                                  and mode in ("full", "horizons") else None)
            train_agent(run_config, method, seed, root / relative, scenarios=scenarios,
                        evaluation_horizons=evaluated_horizons)
            cache[key] = relative
        entry = {"stage": stage, "method": method, "training_seed": seed, "label": label,
                 "latent_dim": model.latent_dim if method == "agrp" else None,
                 "horizon": horizon if horizon is not None else model.horizon if method == "agrp" else None,
                 "transition": model.transition if method == "agrp" else None, "path": cache[key]}
        manifest["runs"].append(entry)
        write_json(root / "manifest.json", manifest)

    write_json(root / "manifest.json", manifest)
    if mode in ("full", "comparison"):
        for seed in config.seeds:
            for method in config.methods:
                add("comparison", method, seed, config.model, method)
    if mode in ("full", "dimensions"):
        for seed in config.seeds:
            for dimension in config.latent_dims:
                add("dimensions", "agrp", seed, replace(config.model, latent_dim=dimension), f"n{dimension}")
    if mode in ("full", "horizons"):
        for seed in config.seeds:
            for horizon in config.horizons:
                # Same run/checkpoint path for all horizons within this seed.
                add("horizon_frozen", "agrp", seed, config.model, f"h{horizon}", horizon=horizon)
    if mode == "online_horizons":
        for seed in config.seeds:
            for horizon in config.horizons:
                add("horizon_online", "agrp", seed, replace(config.model, horizon=horizon), f"h{horizon}")
    if mode == "ablations" or (mode == "full" and config.ablations):
        variants = {"full": config.model, "one_step": replace(config.model, horizon=1),
                    "shared": replace(config.model, transition="shared"),
                    "frozen": replace(config.model, transition="frozen"),
                    "mlp": replace(config.model, transition="mlp")}
        for seed in config.seeds:
            for label, model in variants.items():
                add("ablation", "agrp", seed, model, label)
    manifest["complete"] = True
    write_json(root / "manifest.json", manifest)
    return root
