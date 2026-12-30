from collections import deque
import numpy as np
from .base import BaseAgent, decode_observation
from ..envs.road_network import RoadNetwork
from ..envs.vehicle import Action, action_heading, DELTAS


class RandomAgent(BaseAgent):
    def act(self, observation, action_mask, *, explore=0.0, training=False):
        self.last_diagnostics = {}
        return self.random_action(action_mask)


class GreedyAgent(BaseAgent):
    """Distance heuristic with current local light/occupancy only."""
    def act(self, observation, action_mask, *, explore=0.0, training=False):
        self.last_diagnostics = {}
        if not observation[8]:
            return 0
        x, y, tx, ty, heading = decode_observation(observation, self.environment)
        values = np.full(4, -np.inf)
        for a, occupied in ((1, observation[9]), (2, observation[10]), (3, observation[11])):
            if action_mask[a] and not occupied:
                h = action_heading(heading, Action(a))
                dx, dy = DELTAS[h]
                values[a] = -abs(x + dx - tx) - abs(y + dy - ty)
        if not np.isfinite(values).any():
            return 0
        return self.choose_max(values, np.isfinite(values))


class ShortestPathAgent(BaseAgent):
    """Orientation-aware static shortest path; ignores future dynamic traffic."""
    def __init__(self, *args):
        super().__init__(*args)
        self.network = RoadNetwork(self.environment.width, self.environment.height, self.environment.edges)
        self.routes = {}

    def _first_action(self, x, y, tx, ty, heading):
        key = x, y, tx, ty, heading
        if key in self.routes:
            return self.routes[key]
        queue = deque([(x, y, heading, None)])
        seen = {(x, y, heading)}
        while queue:
            px, py, h, first = queue.popleft()
            if (px, py) == (tx, ty):
                self.routes[key] = first
                return first
            for action in (3, 1, 2):
                nxt_h = int(action_heading(h, Action(action)))
                if not self.network.valid[py, px, nxt_h]:
                    continue
                dx, dy = DELTAS[nxt_h]
                node = px + dx, py + dy, nxt_h
                if node not in seen:
                    seen.add(node)
                    queue.append((*node, action if first is None else first))
        self.routes[key] = 0
        return 0

    def act(self, observation, action_mask, *, explore=0.0, training=False):
        self.last_diagnostics = {}
        if not observation[8]:
            return 0
        action = self._first_action(*decode_observation(observation, self.environment))
        if action and observation[{1: 9, 2: 10, 3: 11}[action]]:
            return 0
        return int(action or 0)
