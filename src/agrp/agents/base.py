import numpy as np


class BaseAgent:
    on_policy = False

    def __init__(self, environment, model_config, training_config, seed):
        self.environment = environment  # immutable public topology/settings, not an environment instance
        self.model_config, self.training_config = model_config, training_config
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.updates = 0
        self.last_diagnostics = {}

    def choose_max(self, values, mask):
        values = np.asarray(values)
        valid = np.flatnonzero(mask)
        if not len(valid):
            raise ValueError("No valid actions")
        best = valid[np.isclose(values[valid], np.max(values[valid]), rtol=0, atol=1e-8)]
        # Seeded tie breaking among greedy maximizers is not epsilon exploration.
        return int(self.rng.choice(best))

    def random_action(self, mask):
        return int(self.rng.choice(np.flatnonzero(mask)))

    def observe(self, transition):
        return None

    def update(self):
        return None

    def finish_budget(self):
        return 0

    @property
    def parameter_count(self):
        return 0

    @property
    def trainable_parameter_count(self):
        return self.parameter_count

    def export_state(self):
        return {"updates": self.updates, "rng": self.rng.bit_generator.state}

    def restore_state(self, state):
        self.updates = state["updates"]
        self.rng.bit_generator.state = state["rng"]


def decode_observation(observation, environment):
    x, y, tx, ty = np.rint(np.asarray(observation[:4]) *
                           [environment.width - 1, environment.height - 1,
                            environment.width - 1, environment.height - 1]).astype(int)
    heading = int(np.argmax(observation[4:8]))
    return int(x), int(y), int(tx), int(ty), heading
