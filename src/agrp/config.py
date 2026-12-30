"""Validated, serializable environment settings."""

from dataclasses import asdict, dataclass, field
from math import isfinite
from pathlib import Path
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class LightConfig:
    enabled: bool = True
    green_duration: int = 3
    period: int = 6
    random_offset: bool = True

    def __post_init__(self):
        if type(self.enabled) is not bool or type(self.random_offset) is not bool:
            raise ValueError("Signal flags must be booleans")
        if (type(self.period) is not int or type(self.green_duration) is not int
                or not 0 < self.green_duration < self.period):
            raise ValueError("Signals require 0 < green_duration < period (integer steps)")


@dataclass(frozen=True)
class FlowConfig:
    enter_probability: float = 0.15
    leave_probability: float = 0.55
    initial_probability: float = 0.15 / 0.70

    def __post_init__(self):
        for value in asdict(self).values():
            if not isinstance(value, (int, float)) or not 0 <= value <= 1:
                raise ValueError("Traffic probabilities must be in [0, 1]")


@dataclass(frozen=True)
class RewardConfig:
    step_cost: float = -1.0
    goal_reward: float = 30.0
    invalid_penalty: float = -2.0
    red_light_penalty: float = -2.0
    blocked_penalty: float = -1.0
    distance_weight: float = 0.5
    gamma: float = 0.95

    def __post_init__(self):
        if any(not isinstance(v, (int, float)) or not isfinite(v) for v in asdict(self).values()):
            raise ValueError("Reward coefficients must be finite numbers")
        if not 0 <= self.gamma <= 1 or self.distance_weight < 0:
            raise ValueError("Require gamma in [0, 1] and nonnegative distance_weight")


@dataclass(frozen=True)
class EnvironmentConfig:
    width: int = 7
    height: int = 6
    max_steps: int = 150
    edges: tuple | None = None
    traffic_lights: LightConfig = field(default_factory=LightConfig)
    traffic_flow: FlowConfig = field(default_factory=FlowConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)

    def __post_init__(self):
        if type(self.width) is not int or type(self.height) is not int or min(self.width, self.height) < 2:
            raise ValueError("Grid width and height must be integers >= 2")
        if type(self.max_steps) is not int or self.max_steps < 1:
            raise ValueError("max_steps must be a positive integer")
        if self.edges is not None:
            object.__setattr__(self, "edges", tuple(tuple(tuple(p) for p in e) for e in self.edges))

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        data = dict(data)
        for key, kind in (("traffic_lights", LightConfig), ("traffic_flow", FlowConfig), ("reward", RewardConfig)):
            if key in data:
                data[key] = kind(**data[key])
        return cls(**data)


def load_config(path=None):
    if path is None:
        return EnvironmentConfig()
    with Path(path).open(encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    if not isinstance(data, dict):
        raise ValueError("Environment configuration must be a YAML mapping")
    return EnvironmentConfig.from_dict(data)
