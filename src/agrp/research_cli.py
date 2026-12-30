"""Research command registration. Heavy dependencies are imported only on use."""
from dataclasses import replace
import json
from pathlib import Path
from .config import PROJECT_ROOT
from .experiment_config import load_experiment_config, METHODS
from .recording import new_run_dir


def configured(args):
    config = load_experiment_config(args.config)
    training, model = config.training, config.model
    if getattr(args, "steps", None) is not None:
        training = replace(training, interaction_steps=args.steps, episodes=None)
    if getattr(args, "device", None) is not None:
        training = replace(training, device=args.device)
    if getattr(args, "latent_dim", None) is not None:
        model = replace(model, latent_dim=args.latent_dim)
    if getattr(args, "horizon", None) is not None:
        model = replace(model, horizon=args.horizon)
    config = replace(config, training=training, model=model)
    if getattr(args, "seeds", None):
        config = replace(config, seeds=tuple(args.seeds))
    if getattr(args, "dims", None):
        config = replace(config, latent_dims=tuple(args.dims))
    if getattr(args, "horizons", None):
        config = replace(config, horizons=tuple(args.horizons))
    return config


def run_training(args):
    from .experiments import run_experiment
    config = configured(args)
    seed = args.seed if args.seed is not None else config.seeds[0]
    config = replace(config, methods=(args.agent,), seeds=(seed,))
    root = new_run_dir(args.output, f"train_{args.agent}")
    run_experiment(config, root, mode="comparison")
    print(f"Checkpoint: {root / 'comparison' / (args.agent + '_seed' + str(seed)) / 'model.pt'}")
    print(f"Run: {root}")


def run_suite(args):
    from .experiments import run_experiment
    config = configured(args)
    mode = {"compare": "comparison", "reproduce": "full", "sweep-n": "dimensions",
            "sweep-k": "online_horizons" if getattr(args, "online", False) else "horizons",
            "ablate": "ablations"}[args.command]
    root = new_run_dir(args.output, f"{config.profile}_{mode}")
    print(f"Experiment: {root}", flush=True)
    run_experiment(config, root, mode=mode)
    if not args.no_report:
        from .reporting.report import generate_report
        print(f"Report: {generate_report(root)}")
    print(f"Completed: {root}")


def run_evaluation(args):
    from .training.checkpoints import load_checkpoint
    from .evaluation.evaluator import evaluate_agent, make_scenarios
    from .envs.scenario import Scenario
    from .recording import write_json
    import torch
    torch.set_num_threads(1)
    agent, checkpoint = load_checkpoint(args.checkpoint, device=args.device or "cpu")
    if args.scenarios:
        scenarios = [Scenario(**s) for s in json.loads(args.scenarios.read_text(encoding="utf-8"))]
    else:
        scenarios = make_scenarios(agent.environment, args.episodes, args.scenario_seed)
    root = new_run_dir(args.output, f"evaluate_{agent.method}")
    _, summary, diagnostics = evaluate_agent(agent, scenarios, output_dir=root, horizon=args.horizon)
    write_json(root / "checkpoint_source.json", {"checkpoint": str(args.checkpoint.resolve()),
                                                "training_steps": checkpoint["training_steps"],
                                                "horizon": args.horizon or getattr(agent, "horizon", None)})
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Evaluation: {root}")


def run_report(args):
    from .reporting.report import generate_report
    root = args.run_dir
    if root is None:
        candidates = list((PROJECT_ROOT / "results" / "experiments").glob("*/manifest.json"))
        if not candidates:
            raise FileNotFoundError("No experiment manifests found; provide --run-dir")
        root = max(candidates, key=lambda p: p.stat().st_mtime).parent
    print(f"Report: {generate_report(root)}")


def add_research_commands(subparsers, positive_int, nonnegative_int):
    for name in ("train", "compare", "reproduce", "sweep-n", "sweep-k", "ablate"):
        parser = subparsers.add_parser(name)
        default_file = "smoke.yaml" if name == "reproduce" else "default.yaml"
        parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / default_file)
        parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results" / "experiments")
        parser.add_argument("--steps", type=positive_int, help="Total real training interactions, including warmup")
        parser.add_argument("--device", choices=("cpu", "cuda"))
        parser.add_argument("--latent-dim", type=positive_int)
        parser.add_argument("--horizon", type=positive_int)
        if name == "train":
            parser.add_argument("--agent", choices=METHODS, default="agrp")
            parser.add_argument("--seed", type=nonnegative_int)
            parser.set_defaults(func=run_training)
        else:
            parser.add_argument("--seeds", type=nonnegative_int, nargs="+")
            parser.add_argument("--no-report", action="store_true")
            parser.set_defaults(func=run_suite)
        if name == "sweep-n":
            parser.add_argument("--dims", type=positive_int, nargs="+")
        if name == "sweep-k":
            parser.add_argument("--horizons", type=positive_int, nargs="+")
            parser.add_argument("--online", action="store_true", help="Train separate models at each horizon")
    parser = subparsers.add_parser("evaluate")
    parser.set_defaults(func=run_evaluation)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--scenarios", type=Path)
    parser.add_argument("--episodes", type=positive_int, default=50)
    parser.add_argument("--scenario-seed", type=nonnegative_int, default=1000042)
    parser.add_argument("--horizon", type=positive_int)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results" / "evaluations")
    parser = subparsers.add_parser("report")
    parser.set_defaults(func=run_report)
    parser.add_argument("--run-dir", type=Path)
