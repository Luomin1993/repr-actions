"""Discrete intersection-level simulation, independent of rendering and agents."""

import copy
import numpy as np
from ..config import EnvironmentConfig
from .observation import observe
from .reward import reward_components
from .road_network import RoadNetwork
from .scenario import Scenario
from .traffic_flow import TrafficFlow
from .traffic_lights import TrafficLights
from .vehicle import Action, AgentVehicle, DELTAS, Heading, action_heading

ENVIRONMENT_VERSION = "markov_occupancy_v1"


class TrafficEnv:
    """Gymnasium-style reset/step API; optional real Gym wrapper in gym_adapter.py.

    `info` contains local/public diagnostics only. Privileged global state is
    accessible exclusively via get_snapshot(), for rendering/recording/debugging.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    def __init__(self, config=None, render_mode=None, assets_dir=None):
        self.config = config or EnvironmentConfig()
        if render_mode not in (None, "human", "rgb_array"):
            raise ValueError("render_mode must be None, human or rgb_array")
        self.render_mode, self.assets_dir = render_mode, assets_dir
        self.network = RoadNetwork(self.config.width, self.config.height, self.config.edges)
        self._rng = np.random.default_rng()
        self._ready = False
        self._renderer = None

    def reset(self, *, seed=None, options=None):
        options = options or {}
        if set(options) - {"scenario"}:
            raise ValueError("Only the scenario reset option is supported")
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        scenario = options.get("scenario")
        if isinstance(scenario, dict):
            scenario = Scenario(**scenario)
        if scenario is None:
            scenario = Scenario.sample(self._rng, self.config.width, self.config.height)
        if not isinstance(scenario, Scenario):
            raise TypeError("scenario must be a Scenario or a mapping")
        scenario.validate(self.network)
        self.scenario = scenario
        self.vehicle = AgentVehicle(*scenario.start, Heading(scenario.heading), *scenario.target)
        self.lights = TrafficLights(self.config.traffic_lights, self.config.width,
                                    self.config.height, scenario.signal_seed)
        self.flow = TrafficFlow(self.config.traffic_flow, self.network.valid, scenario.traffic_seed)
        self.elapsed_steps = 0
        self.terminated = self.truncated = False
        self.total_reward = self.last_reward = 0.0
        self.last_action = None
        self.last_event = "reset"
        self.components = {}
        self.stats = dict(waiting_steps=0, invalid_actions=0, red_light_attempts=0,
                          blocked_attempts=0, distance_travelled=0)
        self.path = [self.vehicle.position]
        self._ready = True
        return self._observation(), self._info()

    def _require_reset(self):
        if not self._ready:
            raise RuntimeError("Call reset() before using the environment")

    def _observation(self):
        return observe(self.vehicle, self.network, self.lights, self.flow, self.elapsed_steps)

    def action_mask(self):
        self._require_reset()
        v = self.vehicle
        return np.array([True] + [self.network.valid[v.y, v.x, action_heading(v.heading, a)]
                                 for a in (Action.LEFT, Action.RIGHT, Action.STRAIGHT)], dtype=bool)

    def _info(self):
        return {"environment_version": ENVIRONMENT_VERSION, "success": self.terminated,
                "elapsed_steps": self.elapsed_steps, "event": self.last_event,
                "action_mask": self.action_mask(), "reward_components": dict(self.components),
                "total_reward": self.total_reward, **self.stats}

    def step(self, action):
        self._require_reset()
        if self.terminated or self.truncated:
            raise RuntimeError("Episode has ended; call reset()")
        if isinstance(action, (bool, np.bool_)) or not isinstance(action, (int, np.integer)) or action not in range(4):
            raise ValueError("Action must be an integer 0=STOP, 1=LEFT, 2=RIGHT, 3=STRAIGHT")
        action = Action(action)
        v, old_distance = self.vehicle, self.vehicle.distance
        new_heading = action_heading(v.heading, action)
        # Priority: STOP, topology, incoming-direction signal, outgoing occupancy.
        if action == Action.STOP:
            event = "wait"
        elif not self.network.valid[v.y, v.x, new_heading]:
            event = "invalid"
        elif not self.lights.green(v.x, v.y, v.heading, self.elapsed_steps):
            event = "red_light"
        elif self.flow.occupied[v.y, v.x, new_heading]:
            event = "blocked"
        else:
            dx, dy = DELTAS[new_heading]
            v.x, v.y, v.heading = v.x + dx, v.y + dy, new_heading
            event = "move"
            self.path.append(v.position)
            self.stats["distance_travelled"] += 1
        if event != "move":
            self.stats["waiting_steps"] += 1
        metric = {"invalid": "invalid_actions", "red_light": "red_light_attempts", "blocked": "blocked_attempts"}.get(event)
        if metric:
            self.stats[metric] += 1
        self.elapsed_steps += 1
        self.flow.advance()
        self.terminated = v.position == v.target
        self.truncated = self.elapsed_steps >= self.config.max_steps and not self.terminated
        self.components = reward_components(self.config.reward, old_distance, v.distance, event, self.terminated)
        self.last_reward = float(sum(self.components.values()))
        self.total_reward += self.last_reward
        self.last_action, self.last_event = int(action), event
        return self._observation(), self.last_reward, self.terminated, self.truncated, self._info()

    def get_snapshot(self):
        """Detached JSON-compatible privileged state; do not give this to policies."""
        self._require_reset()
        v = self.vehicle
        return copy.deepcopy({
            "environment_version": ENVIRONMENT_VERSION,
            "width": self.config.width, "height": self.config.height,
            "max_steps": self.config.max_steps, "edges": self.network.edges,
            "position": v.position, "target": v.target, "heading": int(v.heading),
            "start": self.scenario.start, "time": self.elapsed_steps,
            "lights_enabled": self.config.traffic_lights.enabled,
            "ns_green": [[self.lights.green(x, y, Heading.NORTH, self.elapsed_steps)
                          for x in range(self.config.width)] for y in range(self.config.height)],
            "occupied": self.flow.occupied.tolist(), "path": self.path,
            "observation": self._observation().tolist(), "last_action": self.last_action,
            "event": self.last_event, "last_reward": self.last_reward,
            "total_reward": self.total_reward, "terminated": self.terminated,
            "truncated": self.truncated, "stats": self.stats,
        })

    def render(self):
        self._require_reset()
        if self.render_mode is None:
            return None
        if self._renderer is None:
            from ..rendering.renderer import TrafficRenderer
            self._renderer = TrafficRenderer(self.assets_dir, human=self.render_mode == "human")
        return self._renderer.render(self.get_snapshot())

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
