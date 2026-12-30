import numpy as np
import torch
from .base import BaseAgent, decode_observation


class QLearningAgent(BaseAgent):
    def __init__(self, *args):
        super().__init__(*args)
        self.table = {}

    def key(self, observation):
        return (*decode_observation(observation, self.environment), *(int(v > .5) for v in observation[8:12]))

    def act(self, observation, action_mask, *, explore=0.0, training=False):
        key = self.key(observation)
        self.last_diagnostics = {"seen_state": key in self.table}
        if explore > 0 and self.rng.random() < explore:
            return self.random_action(action_mask)
        return self.choose_max(self.table.get(key, np.zeros(4)), action_mask)

    def observe(self, transition):
        key = self.key(transition.observation)
        q = self.table.setdefault(key, np.zeros(4, dtype=np.float64))
        future = self.table.get(self.key(transition.next_observation), np.zeros(4))
        target = transition.reward
        if not transition.terminated:  # time-limit truncations retain bootstrap
            target += self.training_config.gamma * float(np.max(future[transition.next_action_mask]))
        error = target - q[transition.action]
        q[transition.action] += self.training_config.q_learning_rate * error
        self.updates += 1
        return {"td_error": float(error), "q_states": len(self.table)}

    @property
    def parameter_count(self):
        return len(self.table) * 4

    def table_statistics(self):
        return {"visited_states": len(self.table), "q_entries": self.parameter_count,
                "q_nonzero_entries": sum(int(np.count_nonzero(q)) for q in self.table.values())}

    def export_state(self):
        return {**super().export_state(), "table": {key: torch.as_tensor(q.copy()) for key, q in self.table.items()}}

    def restore_state(self, state):
        super().restore_state(state)
        self.table = {key: value.cpu().numpy().copy() for key, value in state["table"].items()}
