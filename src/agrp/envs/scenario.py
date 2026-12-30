from dataclasses import asdict, dataclass
import numpy as np


@dataclass(frozen=True)
class Scenario:
    start: tuple[int, int]
    target: tuple[int, int]
    heading: int
    traffic_seed: int
    signal_seed: int

    def __post_init__(self):
        object.__setattr__(self, "start", tuple(self.start))
        object.__setattr__(self, "target", tuple(self.target))
        if type(self.heading) is not int or self.heading not in range(4):
            raise ValueError("Scenario heading must be an integer in [0, 3]")
        if any(type(s) is not int or s < 0 for s in (self.traffic_seed, self.signal_seed)):
            raise ValueError("Scenario seeds must be nonnegative integers")

    def to_dict(self):
        return asdict(self)

    def validate(self, network):
        if not network.contains(self.start) or not network.contains(self.target):
            raise ValueError("Scenario start/target outside road network")
        if self.start == self.target:
            raise ValueError("Start and target must differ")

    @classmethod
    def sample(cls, rng, width, height):
        start, target = rng.choice(width * height, 2, replace=False)
        seeds = rng.integers(0, 2**32, size=2, dtype=np.uint64)
        return cls((int(start % width), int(start // width)),
                   (int(target % width), int(target // width)),
                   int(rng.integers(4)), int(seeds[0]), int(seeds[1]))
