from dataclasses import dataclass
from enum import IntEnum


class Action(IntEnum):
    STOP = 0
    LEFT = 1
    RIGHT = 2
    STRAIGHT = 3


class Heading(IntEnum):
    NORTH = 0
    EAST = 1
    SOUTH = 2
    WEST = 3


DELTAS = ((0, -1), (1, 0), (0, 1), (-1, 0))


def action_heading(heading, action):
    return Heading((int(heading) + {Action.STOP: 0, Action.LEFT: -1, Action.RIGHT: 1, Action.STRAIGHT: 0}[action]) % 4)


@dataclass
class AgentVehicle:
    x: int
    y: int
    heading: Heading
    target_x: int
    target_y: int

    @property
    def position(self):
        return self.x, self.y

    @property
    def target(self):
        return self.target_x, self.target_y

    @property
    def distance(self):
        return abs(self.x - self.target_x) + abs(self.y - self.target_y)
