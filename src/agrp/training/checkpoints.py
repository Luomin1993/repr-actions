from dataclasses import asdict
from pathlib import Path
import torch
from ..config import EnvironmentConfig
from ..experiment_config import ModelConfig, TrainingConfig
from ..agents.factory import make_agent


def save_checkpoint(path, agent, *, training_steps, metadata=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"format": "agrp_checkpoint_v1", "method": agent.method, "seed": agent.seed,
                "environment": agent.environment.to_dict(), "model_config": asdict(agent.model_config),
                "training_config": asdict(agent.training_config), "training_steps": training_steps,
                "state": agent.export_state(), "metadata": metadata or {},
                "purpose": "Inference/analysis checkpoint; replay buffer and in-flight episode are not saved"}, path)


def load_checkpoint(path, device="cpu"):
    data = torch.load(Path(path), map_location=device, weights_only=True)
    if data.get("format") != "agrp_checkpoint_v1":
        raise ValueError("Unsupported checkpoint format")
    training = dict(data["training_config"], device=device)
    agent = make_agent(data["method"], EnvironmentConfig.from_dict(data["environment"]),
                       ModelConfig(**data["model_config"]), TrainingConfig(**training), data["seed"])
    agent.restore_state(data["state"])
    if hasattr(agent, "model"):
        agent.model.eval()
    return agent, data
