from pathlib import Path
import argparse
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from agrp.config import PROJECT_ROOT
from agrp.recording import new_run_dir
from agrp.reporting.report import generate_report
from agrp.training.continue_baselines import continue_baselines


def main():
    parser = argparse.ArgumentParser(description="Continue DQN/MCPG and optionally Q-Learning; re-evaluate all four methods")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--scenarios", type=Path, required=True)
    parser.add_argument("--target-steps", type=int, default=3000)
    parser.add_argument("--q-learning-target-steps", type=int, default=None,
                        help="Cumulative Q-Learning budget; omit to keep the existing model")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results/experiments")
    args = parser.parse_args()
    root = new_run_dir(args.output, "baseline_continuation")
    print(f"Experiment: {root}", flush=True)
    continue_baselines(args.source, root, scenarios_path=args.scenarios,
                       target_steps=args.target_steps, expected_episodes=args.episodes,
                       q_learning_target_steps=args.q_learning_target_steps)
    print(f"Report: {generate_report(root)}", flush=True)


if __name__ == "__main__":
    main()
