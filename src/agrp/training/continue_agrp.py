"""Continue AGRP and assemble the current comparison using unchanged control files."""
from pathlib import Path
import hashlib
import json
import os
from ..config import EnvironmentConfig
from ..envs.scenario import Scenario
from ..recording import write_json, runtime_metadata
from .trainer import train_agent


def directory_hashes(folder):
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(folder).rglob("*")) if p.is_file()}


def continue_comparison(config, source_dir, output_dir):
    source, output = Path(source_dir).resolve(), Path(output_dir).resolve()
    original = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    scenarios = [Scenario(**s) for s in json.loads((source / "scenarios.json").read_text(encoding="utf-8"))]
    if len(scenarios) != config.evaluation.episodes:
        raise ValueError("Evaluation episode count must match the source scenario list")
    entries = [e for e in original["runs"] if e["stage"] == "comparison" and e["training_seed"] in config.seeds]
    if config.training.episodes is not None:
        raise ValueError("Continuation must use an interaction-step budget")
    for seed in config.seeds:
        if sum(e["method"] == "agrp" and e["training_seed"] == seed for e in entries) != 1:
            raise ValueError(f"Exactly one source AGRP run is required for seed {seed}")
    # Check all comparison environments before starting a long training session.
    for entry in entries:
        saved_config = json.loads((source / entry["path"] / "config.json").read_text(encoding="utf-8"))
        if EnvironmentConfig.from_dict(saved_config["environment"]) != config.environment:
            raise ValueError("Source comparison uses a different environment")
    output.mkdir(parents=True, exist_ok=True)
    if (output / "manifest.json").exists():
        raise FileExistsError("Experiment already exists")
    hashes = {entry["path"]: directory_hashes(source / entry["path"])
              for entry in entries if entry["method"] != "agrp"}
    write_json(output / "source_control_hashes.json", hashes)
    write_json(output / "scenarios.json", [s.to_dict() for s in scenarios])
    manifest = {"format": "agrp_experiment_v1", "mode": "comparison", "profile": config.profile,
                "config": config.to_dict(), "metadata": runtime_metadata(), "complete": False,
                "source_experiment": str(source), "comparison_protocol": "continued_agrp_frozen_controls",
                "runs": []}
    for entry in entries:
        if entry["method"] != "agrp":
            manifest["runs"].append({**entry, "path": os.path.relpath(source / entry["path"], output).replace(os.sep, "/")})
    write_json(output / "manifest.json", manifest)
    for seed in config.seeds:
        entry = next(e for e in entries if e["method"] == "agrp" and e["training_seed"] == seed)
        checkpoint = source / entry["path"] / "model.pt"
        path = f"comparison/agrp_seed{seed}"
        train_agent(config, "agrp", seed, output / path, scenarios=scenarios,
                    initial_checkpoint=checkpoint, save_experience=True)
        manifest["runs"].append({**entry, "label": "agrp", "path": path})
        write_json(output / "manifest.json", manifest)
    after = {entry["path"]: directory_hashes(source / entry["path"])
             for entry in entries if entry["method"] != "agrp"}
    unchanged = hashes == after
    write_json(output / "controls_verification.json", {"all_files_unchanged": unchanged,
                                                       "checked_files": sum(len(v) for v in hashes.values())})
    if not unchanged:
        raise RuntimeError("Control source files changed during AGRP training")
    order = {"agrp": 0, "q_learning": 1, "dqn": 2, "mcpg": 3}
    manifest["runs"].sort(key=lambda e: (e["training_seed"], order.get(e["method"], 4)))
    manifest["complete"] = True
    write_json(output / "manifest.json", manifest)
    return output
