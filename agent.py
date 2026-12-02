
from enum import Enum
from typing import TypeAlias

import numpy as np
import torch
import torch.nn as nn


State: TypeAlias = tuple[int, int]


class Action(Enum):
    UP = (0, -1)
    DOWN = (0, 1)
    LEFT = (-1, 0)
    RIGHT = (1, 0)


def encode_state(state: State) -> np.ndarray:
    x, y = state

    return np.array([x, y], dtype=np.float32)





class QNetwork(nn.Module):

    def __init__(self, state_size=2, action_size=4):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(state_size, 128),
            nn.ReLU(),

            nn.Linear(128, 128),
            nn.ReLU(),

            nn.Linear(128, action_size)
        )

    def forward(self, state):
        return self.network(state)
