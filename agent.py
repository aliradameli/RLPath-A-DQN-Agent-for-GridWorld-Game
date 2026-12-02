
from enum import Enum
from typing import TypeAlias


State: TypeAlias = tuple[int, int]


class Action(Enum):
    UP = (0, -1)
    DOWN = (0, 1)
    LEFT = (-1, 0)
    RIGHT = (1, 0)
