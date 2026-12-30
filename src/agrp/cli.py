"""Manual inspection, random smoke runs, screenshots and deterministic replay."""

import argparse
import csv
import json
from pathlib import Path
import time
import numpy as np
from .config import PROJECT_ROOT, load_config
from .envs.traffic_env import TrafficEnv
from .recording import (TrajectoryRecorder, load_trajectory, new_run_dir,
                        runtime_metadata, verify_trajectory, write_json)


def random_action(rng, env):
    # A diagnostic sampler, not a learned policy or a research baseline.
    return int(rng.choice(np.flatnonzero(env.action_mask())))


def demo(args):
    from .rendering.renderer import TrafficRenderer
    import pygame
    selected_agent = None
    config = load_config(args.config)
    if args.agent != "human":
        import torch
        torch.set_num_threads(1)
        if args.checkpoint:
            from .training.checkpoints import load_checkpoint
            selected_agent, checkpoint = load_checkpoint(args.checkpoint)
            if selected_agent.method != args.agent:
                raise ValueError("--agent must match the checkpoint method")
            if args.config is not None and config != selected_agent.environment:
                raise ValueError("Demo environment config differs from the checkpoint; omit --config to use its environment")
            config = selected_agent.environment
        else:
            if args.agent not in ("random", "greedy", "shortest_path"):
                raise ValueError("A learned-agent demo requires --checkpoint")
            from .agents.factory import make_agent
            from .experiment_config import ModelConfig, TrainingConfig
            selected_agent = make_agent(args.agent, config, ModelConfig(), TrainingConfig(), args.seed)
    elif args.checkpoint:
        raise ValueError("Specify the learned --agent when supplying a checkpoint")
    env = TrafficEnv(config)
    renderer = TrafficRenderer(args.assets, human=True)
    run = new_run_dir(args.output, "manual")
    write_json(run / "metadata.json", {**runtime_metadata(), "config": env.config.to_dict(), "seed": args.seed})
    seed, episode = args.seed, 0
    observation, info = env.reset(seed=seed)
    if selected_agent:
        selected_agent.rng = np.random.default_rng(seed)
    recorder = TrajectoryRecorder(env)
    if selected_agent:
        recorder.data["policy"] = {"method": selected_agent.method, "checkpoint": str(args.checkpoint) if args.checkpoint else None}
        recorder.data["policy_decisions"] = []
    snapshot = env.get_snapshot()
    previous = None
    rng = np.random.default_rng(seed + 10000)
    clock = pygame.time.Clock()
    autoplay, paused = selected_agent is not None, False
    running = True
    last_step = time.monotonic()
    notice = "每次按键推进一步；红灯或阻塞时按 ↓ 等待"
    keys = {pygame.K_LEFT: 1, pygame.K_a: 1, pygame.K_RIGHT: 2, pygame.K_d: 2,
            pygame.K_UP: 3, pygame.K_w: 3, pygame.K_DOWN: 0, pygame.K_s: 0}
    print(f"Manual session: {run}")

    def automatic_action():
        if selected_agent is None:
            return random_action(rng, env)
        return selected_agent.act(observation, info["action_mask"], explore=0.0, training=False)

    try:
        while running:
            action = None
            action_source = "manual"
            reset_requested = None
            screenshot_requested = False
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    for candidate, rect in renderer.buttons.items():
                        if rect.collidepoint(event.pos):
                            action = candidate
                            action_source = "manual"
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key in keys:
                        action = keys[event.key]
                        action_source = "manual"
                    elif event.key == pygame.K_TAB:
                        autoplay, paused = not autoplay, False
                        notice = (f"{args.agent.upper()} 自动驾驶" if selected_agent else "随机演示：只用于检查交通环境") if autoplay else "手动驾驶"
                    elif event.key == pygame.K_SPACE:
                        if autoplay:
                            paused = not paused
                        else:
                            notice = "手动模式在两次操作之间保持暂停"
                    elif event.key == pygame.K_n:
                        action = automatic_action() if autoplay else (env.last_action if env.last_action is not None else 0)
                        action_source = "policy" if autoplay else "manual"
                    elif event.key == pygame.K_r:
                        reset_requested = seed if event.mod & pygame.KMOD_SHIFT else seed + 1
                    elif event.key == pygame.K_v:
                        renderer.local_view = not renderer.local_view
                    elif event.key == pygame.K_p:
                        renderer.show_path = not renderer.show_path
                    elif event.key == pygame.K_F12:
                        screenshot_requested = True
            if not running:
                break
            if reset_requested is not None:
                recorder.save(run / f"episode_{episode:03d}.json")
                episode += 1
                seed = reset_requested
                observation, info = env.reset(seed=seed)
                rng = np.random.default_rng(seed + 10000)
                if selected_agent:
                    selected_agent.rng = np.random.default_rng(seed)
                recorder = TrajectoryRecorder(env)
                if selected_agent:
                    recorder.data["policy"] = {"method": selected_agent.method, "checkpoint": str(args.checkpoint) if args.checkpoint else None}
                    recorder.data["policy_decisions"] = []
                snapshot, previous = env.get_snapshot(), None
                last_step = time.monotonic()
                notice = f"任务种子 {seed} · Shift+R 可重试同一任务"
                action = None
            now = time.monotonic()
            if autoplay and not paused and action is None and now - last_step >= args.interval and not (env.terminated or env.truncated):
                action = automatic_action()
                action_source = "policy"
            if action is not None and not (env.terminated or env.truncated):
                previous = snapshot
                result = env.step(action)
                observation, _, _, _, info = result
                recorder.append(env, action, result)
                if selected_agent:
                    recorder.data["policy_decisions"].append({"source": action_source,
                                                              "diagnostics": dict(selected_agent.last_diagnostics) if action_source == "policy" else {}})
                snapshot = env.get_snapshot()
                last_step = now
            automatic_label = args.agent.upper() if selected_agent else "随机演示"
            mode = f"{automatic_label} · 已暂停" if autoplay and paused else automatic_label if autoplay else "手动驾驶"
            policy_notice = ""
            if selected_agent and selected_agent.method == "agrp":
                policy_notice = f"N={selected_agent.model_config.latent_dim}  k={selected_agent.horizon}  搜索节点 {selected_agent.last_diagnostics.get('search_nodes', 0)}"
            renderer.render(snapshot, previous=previous, progress=min(1, (now - last_step) / .18),
                            mode=mode, notice=notice, policy_notice=policy_notice, return_array=False)
            if screenshot_requested:
                path = run / f"screenshot_{time.time_ns()}.png"
                renderer.save(path)
                print(f"Screenshot: {path}")
                notice = "截图已保存到当前运行目录"
            clock.tick(60)
    finally:
        recorder.save(run / f"episode_{episode:03d}.json")
        renderer.close()
        env.close()
        print(f"Trajectories saved: {run}")


def screenshot(args):
    from .rendering.renderer import TrafficRenderer
    config = load_config(args.config)
    env = TrafficEnv(config)
    env.reset(seed=args.seed)
    renderer = TrafficRenderer(args.assets)
    path = Path(args.file) if args.file else new_run_dir(args.output, "preview") / "environment.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        renderer.local_view = args.local
        renderer.render(env.get_snapshot(), mode="环境审核", return_array=False)
        renderer.save(path)
        print(f"Screenshot: {path.resolve()}")
        if renderer.assets.problems:
            print(f"Geometric fallback used for {len(renderer.assets.problems)} assets")
    finally:
        renderer.close()
        env.close()


def benchmark(args):
    config = load_config(args.config)
    env = TrafficEnv(config)
    run = new_run_dir(args.output, "random_smoke")
    write_json(run / "metadata.json", {**runtime_metadata(), "config": config.to_dict(),
                                       "seed": args.seed, "episodes": args.episodes,
                                       "sampler": "uniform_static_valid_actions"})
    rng = np.random.default_rng(args.seed + 10000)
    rows, scenarios = [], []
    started = time.perf_counter()
    total_steps = 0
    try:
        for episode in range(args.episodes):
            env.reset(seed=args.seed + episode)
            scenarios.append(env.scenario.to_dict())
            recorder = TrajectoryRecorder(env) if episode == 0 else None
            while not (env.terminated or env.truncated):
                action = random_action(rng, env)
                result = env.step(action)
                if recorder:
                    recorder.append(env, action, result)
            row = {"episode": episode, "scenario_seed": args.seed + episode,
                   "success": env.terminated, "steps": env.elapsed_steps,
                   "total_reward": env.total_reward, **env.stats}
            rows.append(row)
            total_steps += env.elapsed_steps
            if recorder:
                recorder.save(run / "episode_000.json")
    finally:
        env.close()
    elapsed = time.perf_counter() - started
    successful_steps = [r["steps"] for r in rows if r["success"]]
    summary = {"purpose": "Environment smoke test only; not an algorithm comparison",
               "episodes": args.episodes, "total_steps": total_steps,
               "success_rate": len(successful_steps) / args.episodes,
               "mean_success_steps": float(np.mean(successful_steps)) if successful_steps else None,
               "mean_capped_steps": total_steps / args.episodes,
               "wall_seconds": elapsed, "steps_per_second": total_steps / elapsed}
    with (run / "episodes.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(run / "scenarios.json", scenarios)
    write_json(run / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Results: {run}")


def replay(args):
    data = load_trajectory(args.file)
    verified = verify_trajectory(data)
    print(f"Verified {verified} transitions against recorded states")
    if args.verify_only:
        return
    from .rendering.renderer import TrafficRenderer
    import pygame
    renderer = TrafficRenderer(args.assets, human=True)
    index, running, playing = 0, True, False
    clock = pygame.time.Clock()
    last = time.monotonic()
    try:
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_SPACE:
                        playing = not playing
                    elif event.key in (pygame.K_RIGHT, pygame.K_n):
                        index = min(index + 1, len(data["frames"]) - 1)
                    elif event.key == pygame.K_LEFT:
                        index = max(index - 1, 0)
                    elif event.key == pygame.K_r:
                        index = 0
                    elif event.key == pygame.K_v:
                        renderer.local_view = not renderer.local_view
                    elif event.key == pygame.K_p:
                        renderer.show_path = not renderer.show_path
            now = time.monotonic()
            if playing and now - last >= args.interval:
                index = min(index + 1, len(data["frames"]) - 1)
                last = now
                if index == len(data["frames"]) - 1:
                    playing = False
            renderer.render(data["frames"][index], mode=f"轨迹回放 {index}/{verified}",
                            notice="Space 播放/暂停 · ← → 逐步浏览 · R 回到开头", replay=True, return_array=False)
            clock.tick(60)
    finally:
        renderer.close()


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def nonnegative_int(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return number


def positive_float(value):
    number = float(value)
    if not np.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be finite and positive")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description="AGRP environment, learning, evaluation and reproduction tools")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, func in (("demo", demo), ("benchmark", benchmark), ("screenshot", screenshot), ("replay", replay)):
        command = sub.add_parser(name)
        command.set_defaults(func=func)
        command.add_argument("--assets", type=Path, help="Override asset folder")
        command.add_argument("--output", type=Path, default=PROJECT_ROOT / "results" / "runs")
        if name != "replay":
            command.add_argument("--config", type=Path)
            command.add_argument("--seed", type=nonnegative_int, default=42)
        if name in ("demo", "replay"):
            command.add_argument("--interval", type=positive_float, default=0.45)
        if name == "demo":
            command.add_argument("--agent", choices=("human", "random", "greedy", "shortest_path", "agrp", "dqn", "mcpg", "q_learning"), default="human")
            command.add_argument("--checkpoint", type=Path)
        if name == "benchmark":
            command.add_argument("--episodes", type=positive_int, default=100)
        if name == "screenshot":
            command.add_argument("--file", type=Path)
            command.add_argument("--local", action="store_true")
        if name == "replay":
            command.add_argument("file", type=Path)
            command.add_argument("--verify-only", action="store_true")
    from .research_cli import add_research_commands
    add_research_commands(sub, positive_int, nonnegative_int)
    args = parser.parse_args(argv)
    args.func(args)
