from pathlib import Path
import argparse
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from agrp.config import PROJECT_ROOT
from agrp.experiment_config import load_experiment_config
from agrp.recording import new_run_dir
from agrp.training.continue_agrp import continue_comparison
from agrp.reporting.report import generate_report


def main():
    parser = argparse.ArgumentParser(description="Continue AGRP training; preserve the existing control methods")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/agrp_training.yaml")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results/experiments")
    args = parser.parse_args()
    config = load_experiment_config(args.config)
    root = new_run_dir(args.output, "agrp")
    print(f"Experiment: {root}", flush=True)
    continue_comparison(config, args.source, root)
    print(f"Report: {generate_report(root)}", flush=True)


if __name__ == "__main__":
    main()
