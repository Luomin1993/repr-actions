"""Full-state audit recordings, separate from the policy's observation stream."""

from datetime import datetime
import importlib.metadata
import json
import platform
import hashlib
import os
from pathlib import Path
import numpy as np
from .envs.traffic_env import ENVIRONMENT_VERSION


def jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [jsonable(v) for v in value]
    return value


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(jsonable(data), stream, ensure_ascii=False, indent=2, allow_nan=False)


def new_run_dir(root, label):
    path = Path(root) / (datetime.now().strftime("%Y%m%d_%H%M%S_%f") + "_" + label)
    path.mkdir(parents=True, exist_ok=False)
    return path


def runtime_metadata():
    versions = {}
    for package in ("numpy", "PyYAML", "pygame-ce", "pygame", "gymnasium", "torch", "pandas", "scipy", "matplotlib"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    digest = hashlib.sha256()
    package = Path(__file__).resolve().parent
    for source in sorted(package.rglob("*.py")):
        digest.update(source.relative_to(package).as_posix().encode("utf-8"))
        digest.update(source.read_bytes())
    return {"environment_version": ENVIRONMENT_VERSION, "python": platform.python_version(),
            "platform": platform.platform(), "processor": platform.processor(),
            "logical_cpu_count": os.cpu_count(), "source_sha256": digest.hexdigest(),
            "dependencies": versions}


class TrajectoryRecorder:
    def __init__(self, env):
        self.data = {"format": "agrp_trajectory_v1", "metadata": runtime_metadata(),
                     "config": env.config.to_dict(), "scenario": env.scenario.to_dict(),
                     "frames": [env.get_snapshot()], "transitions": []}

    def append(self, env, action, result):
        obs, reward, terminated, truncated, info = result
        self.data["transitions"].append({"action": int(action), "observation": obs.copy(),
                                          "reward": reward, "terminated": terminated,
                                          "truncated": truncated, "info": info})
        self.data["frames"].append(env.get_snapshot())

    def save(self, path):
        write_json(path, self.data)


def load_trajectory(path):
    with Path(path).open(encoding="utf-8") as stream:
        data = json.load(stream)
    if data.get("format") != "agrp_trajectory_v1" or not data.get("frames"):
        raise ValueError("Not an AGRP trajectory v1 recording")
    if len(data["frames"]) != len(data["transitions"]) + 1:
        raise ValueError("Trajectory frame/transition count mismatch")
    return data


def verify_trajectory(data):
    """Re-run recorded actions and compare all local outputs and global snapshots."""
    from .config import EnvironmentConfig
    from .envs.traffic_env import TrafficEnv
    env = TrafficEnv(EnvironmentConfig.from_dict(data["config"]))
    try:
        env.reset(options={"scenario": data["scenario"]})
        if jsonable(env.get_snapshot()) != data["frames"][0]:
            raise ValueError("Initial state differs from recording")
        for i, record in enumerate(data["transitions"], 1):
            obs, reward, terminated, truncated, info = env.step(record["action"])
            actual = jsonable(dict(action=record["action"], observation=obs, reward=reward,
                                   terminated=terminated, truncated=truncated, info=info))
            if actual != record or jsonable(env.get_snapshot()) != data["frames"][i]:
                raise ValueError(f"Recording differs at step {i}")
    finally:
        env.close()
    return len(data["transitions"])
