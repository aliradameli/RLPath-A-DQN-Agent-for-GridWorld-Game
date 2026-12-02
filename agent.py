
from enum import Enum
from typing import TypeAlias

import numpy as np
import torch
import torch.nn as nn

from collections import deque
import random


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

    def __init__(self, state_size=2, action_size=4, dtype=torch.float32):
        super().__init__()
        self.dtype = dtype

        self.network = nn.Sequential(
            nn.Linear(state_size, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_size),
        )

        self.to(dtype=self.dtype)

    def forward(self, state):
        state = state.to(dtype=self.dtype)
        return self.network(state)


class ReplayBuffer:
    def __init__(self, capacity=10_000):
        self.buffer = deque(maxlen=capacity)

    def add(
        self,
        state,
        action,
        reward,
        next_state,
        terminated,
        truncated
    ):
        experience = (
            state,
            action,
            reward,
            next_state,
            terminated,
            truncated
        )

        self.buffer.append(experience)

    def sample(self, batch_size):
        return random.sample(self.buffer, batch_size)

    def __len__(self):
        return len(self.buffer)

class DQNAgent:
    def __init__(self):
        self.q_network = QNetwork()
        self.replay_buffer = ReplayBuffer()
        self.actions = list(Action)

    def select_action(self, state, epsilon):
        # Exploration: choose a random action
        if random.random() < epsilon:
            return random.choice(self.actions)

        # Exploitation: choose the action with the highest Q-value
        state_tensor = torch.tensor(
            encode_state(state),
            dtype=torch.float32
        ).unsqueeze(0)

        with torch.no_grad():
            q_values = self.q_network(state_tensor)

        action_index = int(torch.argmax(q_values, dim=1).item())
        return self.actions[action_index]