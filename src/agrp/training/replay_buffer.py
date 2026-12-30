from dataclasses import dataclass
import numpy as np
import torch


@dataclass(frozen=True)
class Transition:
    observation: np.ndarray
    action: int
    reward: float
    next_observation: np.ndarray
    terminated: bool
    truncated: bool
    action_mask: np.ndarray
    next_action_mask: np.ndarray


class ReplayBuffer:
    def __init__(self, capacity, seed=0):
        self.capacity = capacity
        self.observations = np.empty((capacity, 12), dtype=np.float32)
        self.next_observations = np.empty_like(self.observations)
        self.actions = np.empty(capacity, dtype=np.int64)
        self.rewards = np.empty(capacity, dtype=np.float32)
        self.terminated = np.empty(capacity, dtype=bool)
        self.truncated = np.empty(capacity, dtype=bool)
        self.next_masks = np.empty((capacity, 4), dtype=bool)
        self.position = self.size = 0
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.size

    def add(self, transition):
        i = self.position
        self.observations[i] = transition.observation
        self.next_observations[i] = transition.next_observation
        self.actions[i], self.rewards[i] = transition.action, transition.reward
        self.terminated[i], self.truncated[i] = transition.terminated, transition.truncated
        self.next_masks[i] = transition.next_action_mask
        self.position = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, device="cpu"):
        if not 0 < batch_size <= self.size:
            raise ValueError("Not enough replay samples")
        index = self.rng.choice(self.size, batch_size, replace=False)
        arrays = {"observation": self.observations, "next_observation": self.next_observations,
                  "action": self.actions, "reward": self.rewards, "terminated": self.terminated,
                  "truncated": self.truncated, "next_mask": self.next_masks}
        return {key: torch.as_tensor(value[index], device=device) for key, value in arrays.items()}
