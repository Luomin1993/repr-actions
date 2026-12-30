"""A selected explanatory case, explicitly separate from evaluation evidence."""
from pathlib import Path
from ..config import EnvironmentConfig, FlowConfig, LightConfig
from ..envs.scenario import Scenario
from ..envs.traffic_env import TrafficEnv
from ..recording import TrajectoryRecorder, load_trajectory, write_json


def explanatory_case(output_dir):
    output = Path(output_dir)
    summary_path = output / "case.json"
    if summary_path.exists():
        import json
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        return summary, {name: load_trajectory(output / f"{name}.json") for name in ("short", "detour")}
    config = EnvironmentConfig(width=3, height=3, max_steps=60,
                                traffic_lights=LightConfig(period=12, green_duration=6),
                                traffic_flow=FlowConfig(0, 1, 0))
    # Chosen illustrative signal seed: a two-edge route waits longer than a four-edge detour.
    scenario = Scenario((0, 1), (2, 1), 1, 1, 20)
    summary = {"purpose": "Selected explanatory scenario; not aggregate algorithm evidence",
               "config": config.to_dict(), "scenario": scenario.to_dict(), "routes": {}}
    recordings = {}
    for name, actions in (("short", [3, 3]), ("detour", [1, 2, 3, 2])):
        env = TrafficEnv(config)
        observation, info = env.reset(options={"scenario": scenario})
        recorder = TrajectoryRecorder(env)
        index = 0
        while not (env.terminated or env.truncated):
            action = actions[index] if observation[8] else 0
            result = env.step(action)
            recorder.append(env, action, result)
            observation, _, _, _, info = result
            if info["event"] == "move":
                index += 1
        summary["routes"][name] = {"steps": env.elapsed_steps, "success": env.terminated,
                                   "distance": env.stats["distance_travelled"], "waits": env.stats["waiting_steps"]}
        recorder.save(output / f"{name}.json")
        recordings[name] = load_trajectory(output / f"{name}.json")
        env.close()
    write_json(summary_path, summary)
    return summary, recordings
