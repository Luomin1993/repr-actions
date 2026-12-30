import numpy as np


class TrafficFlow:
    """Independent exogenous Markov occupancy, not persistent individual vehicles."""

    def __init__(self, config, valid, seed):
        self.config, self.valid = config, valid
        self.rng = np.random.default_rng(seed)
        self.occupied = (self.rng.random(valid.shape) < config.initial_probability) & valid

    def advance(self):
        draw = self.rng.random(self.valid.shape)
        self.occupied = np.where(self.occupied, draw >= self.config.leave_probability,
                                 draw < self.config.enter_probability) & self.valid
