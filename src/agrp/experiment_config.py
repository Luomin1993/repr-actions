"""Experiment contracts. Budgets count real environment interactions, including warmup."""
from dataclasses import asdict, dataclass, field
from pathlib import Path
import math
import yaml
from .config import EnvironmentConfig

METHODS = ("agrp", "q_learning", "dqn", "mcpg", "random", "greedy", "shortest_path")


@dataclass(frozen=True)
class ModelConfig:
    latent_dim: int = 3
    horizon: int = 3
    hidden_dim: int = 32
    transition: str = "matrices"
    reward_model: str = "latent_state"
    dynamics_weight: float = 1.0
    reward_weight: float = 1.0
    matrix_regularization: float = 0.0001
    variance_weight: float = 0.0
    variance_floor: float = 0.1
    max_search_nodes: int = 100000

    def __post_init__(self):
        if self.transition not in ("matrices", "shared", "frozen", "mlp"):
            raise ValueError("Unknown transition variant")
        if self.reward_model not in ("latent_state", "action_conditioned"):
            raise ValueError("Unknown reward model")
        for name in ("latent_dim", "horizon", "hidden_dim", "max_search_nodes"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if sum(4**i for i in range(1, self.horizon + 1)) > self.max_search_nodes:
            raise ValueError("Requested exhaustive horizon exceeds max_search_nodes")
        for name in ("dynamics_weight", "reward_weight", "matrix_regularization", "variance_weight", "variance_floor"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")


@dataclass(frozen=True)
class TrainingConfig:
    interaction_steps: int = 10000
    episodes: int | None = None
    warmup_steps: int = 1000
    warmup_greedy_fraction: float = 0.0
    batch_size: int = 128
    replay_capacity: int = 50000
    learning_rate: float = 0.001
    gamma: float = 0.95
    epsilon_start: float = 0.30
    epsilon_end: float = 0.05
    train_every: int = 1
    updates_per_step: int = 1
    target_update_interval: int = 200
    gradient_clip: float = 1.0
    q_learning_rate: float = 0.1
    entropy_weight: float = 0.01
    evaluation_interval: int = 1000
    torch_threads: int = 1
    device: str = "cpu"

    def __post_init__(self):
        for name in ("interaction_steps", "batch_size", "replay_capacity", "train_every", "updates_per_step", "target_update_interval", "evaluation_interval", "torch_threads"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.episodes is not None and (type(self.episodes) is not int or self.episodes < 1):
            raise ValueError("episodes must be positive or null")
        if type(self.warmup_steps) is not int or self.warmup_steps < 0:
            raise ValueError("warmup_steps must be a nonnegative integer")
        if self.batch_size > self.replay_capacity:
            raise ValueError("batch_size cannot exceed replay_capacity")
        for name in ("gamma", "epsilon_start", "epsilon_end", "warmup_greedy_fraction", "q_learning_rate"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        for name in ("learning_rate", "gradient_clip"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not math.isfinite(self.entropy_weight) or self.entropy_weight < 0:
            raise ValueError("entropy_weight must be finite and nonnegative")
        if self.device not in ("cpu", "cuda"):
            raise ValueError("device must be cpu or cuda")


@dataclass(frozen=True)
class EvaluationConfig:
    episodes: int = 50
    scenario_seed: int = 1000042
    diagnostic_episodes: int = 12

    def __post_init__(self):
        if type(self.episodes) is not int or self.episodes < 1:
            raise ValueError("Evaluation episodes must be positive")
        if type(self.scenario_seed) is not int or self.scenario_seed < 0:
            raise ValueError("scenario_seed must be nonnegative")
        if type(self.diagnostic_episodes) is not int or self.diagnostic_episodes < 0:
            raise ValueError("diagnostic_episodes must be nonnegative")


@dataclass(frozen=True)
class ExperimentConfig:
    profile: str = "development"
    seeds: tuple = (42, 43, 44)
    methods: tuple = ("agrp", "q_learning", "dqn", "mcpg")
    latent_dims: tuple = (2, 3, 4, 7)
    horizons: tuple = (1, 3, 5, 7)
    ablations: bool = True
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    def __post_init__(self):
        for name in ("seeds", "methods", "latent_dims", "horizons"):
            values = tuple(getattr(self, name))
            if not values or len(values) != len(set(values)):
                raise ValueError(f"{name} must be nonempty without duplicates")
            object.__setattr__(self, name, values)
        if any(type(s) is not int or s < 0 for s in self.seeds):
            raise ValueError("seeds must contain nonnegative integers")
        if set(self.methods) - set(METHODS):
            raise ValueError("Unknown method")
        if any(type(n) is not int or n < 1 for n in (*self.latent_dims, *self.horizons)):
            raise ValueError("Dimensions and horizons must be positive integers")
        if any(sum(4**i for i in range(1, h + 1)) > self.model.max_search_nodes for h in self.horizons):
            raise ValueError("A sweep horizon exceeds the exhaustive search budget")
        if self.training.gamma != self.environment.reward.gamma:
            raise ValueError("Training discount must match potential-shaping discount")
        if self.profile not in ("smoke", "development", "fair", "historical"):
            raise ValueError("Unknown experimental profile")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        data = dict(data)
        for key, kind in (("model", ModelConfig), ("training", TrainingConfig), ("evaluation", EvaluationConfig)):
            if key in data:
                data[key] = kind(**data[key])
        if "environment" in data:
            data["environment"] = EnvironmentConfig.from_dict(data["environment"])
        return cls(**data)


def load_experiment_config(path=None):
    if path is None:
        return ExperimentConfig()
    with Path(path).open(encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    return ExperimentConfig.from_dict(data)
