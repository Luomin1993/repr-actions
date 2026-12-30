import copy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .base import BaseAgent
from ..models import AGRPModel
from ..planning import ExhaustivePlanner
from ..training.replay_buffer import ReplayBuffer


def small_network(hidden):
    return nn.Sequential(nn.Linear(12, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 4))


def discounted_targets(rewards, terminated, next_values, gamma):
    return rewards + gamma * (~terminated).to(rewards.dtype) * next_values


class NeuralAgent(BaseAgent):
    def initialize(self, model):
        self.device = torch.device(self.training_config.device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but this PyTorch installation has no available CUDA device")
        self.model = model.to(self.device)
        self.optimizer = torch.optim.Adam((p for p in self.model.parameters() if p.requires_grad),
                                          lr=self.training_config.learning_rate)

    def optimize(self, loss):
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(self.model.parameters(), self.training_config.gradient_clip,
                                       error_if_nonfinite=True)
        self.optimizer.step()
        self.updates += 1
        return float(norm)

    @property
    def parameter_count(self):
        return sum(p.numel() for p in self.model.parameters())

    @property
    def trainable_parameter_count(self):
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)

    def export_state(self):
        return {**super().export_state(), "model": self.model.state_dict(), "optimizer": self.optimizer.state_dict()}

    def restore_state(self, state):
        super().restore_state(state)
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])


class AGRPAgent(NeuralAgent):
    def __init__(self, *args):
        super().__init__(*args)
        self.initialize(AGRPModel(self.model_config))
        self.buffer = ReplayBuffer(self.training_config.replay_capacity, self.seed + 1)
        self.planner = ExhaustivePlanner(self.training_config.gamma, self.model_config.max_search_nodes)
        self.horizon = self.model_config.horizon

    def act(self, observation, action_mask, *, explore=0.0, training=False):
        if explore > 0 and self.rng.random() < explore:
            self.last_diagnostics = {"search_nodes": 0, "planner_tensor_bytes": 0}
            return self.random_action(action_mask)
        plan = self.planner.plan(self.model, observation, action_mask, self.horizon)
        self.last_diagnostics = {"search_nodes": plan.nodes, "search_leaves": plan.leaves,
                                 "planner_tensor_bytes": plan.tensor_bytes, "plan_value": plan.value,
                                 "plan_sequence": plan.sequence}
        return plan.action

    def observe(self, transition):
        self.buffer.add(transition)

    def update(self):
        if len(self.buffer) < self.training_config.batch_size:
            return None
        batch = self.buffer.sample(self.training_config.batch_size, self.device)
        self.model.train()
        loss, metrics = self.model.losses(batch["observation"], batch["action"], batch["reward"], batch["next_observation"])
        grad_norm = self.optimize(loss)
        return {**{k: float(v) for k, v in metrics.items()}, "gradient_norm": grad_norm}


class DQNAgent(NeuralAgent):
    def __init__(self, *args):
        super().__init__(*args)
        self.initialize(small_network(self.model_config.hidden_dim))
        self.target = copy.deepcopy(self.model).eval()
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.buffer = ReplayBuffer(self.training_config.replay_capacity, self.seed + 1)

    @torch.inference_mode()
    def act(self, observation, action_mask, *, explore=0.0, training=False):
        self.last_diagnostics = {}
        if explore > 0 and self.rng.random() < explore:
            return self.random_action(action_mask)
        values = self.model(torch.as_tensor(observation, dtype=torch.float32, device=self.device)).cpu().numpy()
        return self.choose_max(values, action_mask)

    def observe(self, transition):
        self.buffer.add(transition)

    def update(self):
        if len(self.buffer) < self.training_config.batch_size:
            return None
        batch = self.buffer.sample(self.training_config.batch_size, self.device)
        with torch.no_grad():
            next_values = self.target(batch["next_observation"]).masked_fill(~batch["next_mask"], -torch.inf).max(dim=1).values
            target = discounted_targets(batch["reward"], batch["terminated"], next_values, self.training_config.gamma)
        prediction = self.model(batch["observation"]).gather(1, batch["action"][:, None]).squeeze(1)
        loss = F.smooth_l1_loss(prediction, target)
        norm = self.optimize(loss)
        if self.updates % self.training_config.target_update_interval == 0:
            self.target.load_state_dict(self.model.state_dict())
        return {"loss": float(loss.detach()), "td_error": float((prediction.detach() - target).abs().mean()),
                "gradient_norm": norm}

    def export_state(self):
        return {**super().export_state(), "target": self.target.state_dict()}

    def restore_state(self, state):
        super().restore_state(state)
        self.target.load_state_dict(state["target"])


class MCPGAgent(NeuralAgent):
    """REINFORCE reconstruction, not a tree search and not an off-policy method."""
    on_policy = True

    def __init__(self, *args):
        super().__init__(*args)
        self.initialize(small_network(self.model_config.hidden_dim))
        self.episode = []

    @torch.inference_mode()
    def act(self, observation, action_mask, *, explore=0.0, training=False):
        self.last_diagnostics = {}
        logits = self.model(torch.as_tensor(observation, dtype=torch.float32, device=self.device))
        mask = torch.as_tensor(action_mask, dtype=torch.bool, device=self.device)
        logits = logits.masked_fill(~mask, -torch.inf)
        if training:
            probs = torch.softmax(logits, dim=-1).cpu().numpy().astype(np.float64)
            probs /= probs.sum()
            return int(self.rng.choice(4, p=probs))
        return self.choose_max(logits.cpu().numpy(), action_mask)

    def observe(self, transition):
        self.episode.append(transition)
        if not (transition.terminated or transition.truncated):
            return None
        returns, value = [], 0.0
        for item in reversed(self.episode):
            value = item.reward + self.training_config.gamma * value
            returns.append(value)
        returns = torch.as_tensor(returns[::-1], dtype=torch.float32, device=self.device)
        advantages = ((returns - returns.mean()) / (returns.std(unbiased=False) + 1e-8)
                      if len(returns) > 1 and float(returns.std(unbiased=False)) > 1e-8 else returns)
        observations = torch.as_tensor(np.stack([t.observation for t in self.episode]), device=self.device)
        masks = torch.as_tensor(np.stack([t.action_mask for t in self.episode]), device=self.device)
        actions = torch.as_tensor([t.action for t in self.episode], device=self.device)
        distribution = torch.distributions.Categorical(logits=self.model(observations).masked_fill(~masks, -torch.inf))
        entropy = distribution.entropy().mean()
        loss = -(distribution.log_prob(actions) * advantages.detach()).mean() - self.training_config.entropy_weight * entropy
        length = len(self.episode)
        norm = self.optimize(loss)
        self.episode.clear()
        return {"loss": float(loss.detach()), "entropy": float(entropy.detach()),
                "gradient_norm": norm, "episode_length": length}

    def finish_budget(self):
        discarded = len(self.episode)
        self.episode.clear()
        return discarded
