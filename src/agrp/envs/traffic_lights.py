import numpy as np


class TrafficLights:
    def __init__(self, config, width, height, seed):
        self.config = config
        rng = np.random.default_rng(seed)
        self.offsets = (rng.integers(config.period, size=(height, width))
                        if config.random_offset else np.zeros((height, width), dtype=int))

    def green(self, x, y, heading, time):
        if not self.config.enabled:
            return True
        north_south = (time + self.offsets[y, x]) % self.config.period < self.config.green_duration
        return bool(north_south == (int(heading) % 2 == 0))
