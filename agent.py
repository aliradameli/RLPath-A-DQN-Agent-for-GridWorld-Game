
from typing import TypeAlias

import numpy as np
import torch
import torch.nn as nn

import torch.nn.functional as F
from collections import deque
import random
from grid_world import Direction


State: TypeAlias = tuple[int, int]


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
        self.target_network = QNetwork()
        self.update_target_network()
        self.target_network.eval()
        self.replay_buffer = ReplayBuffer()
        self.actions = list(Direction)
        self.optimizer = torch.optim.Adam(
        self.q_network.parameters(),
        lr=0.001
)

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
    def update_target_network(self):
        self.target_network.load_state_dict(self.q_network.state_dict())
    
    def learn(self, batch_size=32, gamma=0.99):
        if len(self.replay_buffer) < batch_size:
            return None

        batch = self.replay_buffer.sample(batch_size)

        states, actions, rewards, next_states, terminated, truncated = zip(*batch)

        states = torch.tensor(
            np.array([encode_state(s) for s in states]),
            dtype=torch.float32
        )

        actions = torch.tensor(
            [self.actions.index(a) for a in actions],
            dtype=torch.int64
        ).unsqueeze(1)

        rewards = torch.tensor(rewards, dtype=torch.float32)

        next_states = torch.tensor(
            np.array([encode_state(s) for s in next_states]),
            dtype=torch.float32
        )

        terminated = torch.tensor(terminated, dtype=torch.float32)

        # Q(s, a): مقدار Q برای اکشنی که واقعاً انتخاب شده
        predicted_q = self.q_network(states).gather(1, actions).squeeze(1)

        # مقدار بهترین اکشن در حالت بعدی
        with torch.no_grad():
            next_q = self.target_network(next_states).max(dim=1).values
            
        # اگر به هدف رسیده‌ایم، مقدار آینده نباید وارد هدف شود
        target_q = rewards + gamma * (1.0 - terminated) * next_q

        loss = F.mse_loss(predicted_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss.item()