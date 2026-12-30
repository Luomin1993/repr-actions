"""Evaluate original and current AGRP on the same new, held-out scenarios."""
from pathlib import Path
import argparse
import json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch
import pandas as pd
from agrp.training.checkpoints import load_checkpoint
from agrp.evaluation.evaluator import evaluate_agent, make_scenarios, write_csv
from agrp.recording import write_json


def main():
    parser = argparse.ArgumentParser(description="Verify AGRP checkpoints on a new fixed test set")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43])
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--scenario-seed", type=int, default=3000042)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("episodes must be positive")
    torch.set_num_threads(1)
    root = args.run_dir / "verification"
    root.mkdir(parents=True, exist_ok=True)
    summary_file = root / "comparison.csv"
    rows = pd.read_csv(summary_file).to_dict("records") if summary_file.exists() else []
    for seed in args.seeds:
        checkpoints = [args.source / f"comparison/agrp_seed{seed}/model.pt",
                       args.run_dir / f"comparison/agrp_seed{seed}/model.pt"]
        scenario_data = None
        for checkpoint in checkpoints:
            agent, metadata = load_checkpoint(checkpoint)
            scenarios = make_scenarios(agent.environment, args.episodes, args.scenario_seed)
            serialized = [s.to_dict() for s in scenarios]
            if scenario_data is not None and serialized != scenario_data:
                raise ValueError("Original and final environments generated different test scenarios")
            scenario_data = serialized
            if (root / "scenarios.json").exists():
                if json.loads((root / "scenarios.json").read_text(encoding="utf-8")) != json.loads(json.dumps(serialized)):
                    raise ValueError("Verification scenarios differ from the existing run")
            else:
                write_json(root / "scenarios.json", serialized)
            steps = metadata["training_steps"]
            folder = root / f"seed{seed}/step_{steps:07d}"
            if folder.exists():
                raise FileExistsError(f"Verification already exists: {folder}")
            _, summary, diagnostics = evaluate_agent(agent, scenarios, output_dir=folder, diagnostic_episodes=20)
            row = {"method": "agrp", "training_seed": seed, "training_steps": steps,
                   "checkpoint": str(checkpoint.resolve()), **summary,
                   "latent_variance": diagnostics.get("latent_variance"),
                   "rollout_reward_mae": diagnostics.get("rollout_reward_mae")}
            rows.append(row)
            write_csv(summary_file, rows)
            write_json(root / "metadata.json", {"purpose": "New fixed scenarios, never used for training or checkpoint selection",
                                                "scenario_seed": args.scenario_seed, "episodes_per_seed": args.episodes,
                                                "control_methods": "Unchanged; only AGRP checkpoints evaluated here"})
            print(f"[verify AGRP seed={seed} steps={steps}] success={summary['success_rate']:.1%} capped_steps={summary['mean_capped_steps']:.2f}", flush=True)


if __name__ == "__main__":
    main()
