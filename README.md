# RLPath: DQN Agent for GridWorld

A small Pygame grid-world where a Deep Q-Network (DQN) agent learns to reach a goal while avoiding obstacles. The board updates as the agent trains, so you can watch its actions live.

![GridWorld game showing the agent, goal, and obstacles](img.png)

## Features

- 6 × 6 grid with a fixed start, goal, and obstacle layout
- DQN with experience replay and a periodically synchronized target network
- Epsilon-greedy action selection
- Live rendering during training at 5 frames per second

## Requirements

- Python 3
- Packages listed in [`requirements.txt`](requirements.txt): NumPy, Pygame, and PyTorch

## Setup

Create and activate a virtual environment, then install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

## Run

```bash
python main.py
```

The agent trains for up to 100,000 episodes, with a maximum of 500 moves per episode. It takes one action per rendered frame; optimizer updates begin once the replay buffer contains a full batch of 32 experiences. Close the game window to exit.

## Training Details

- The agent observes its grid coordinates and chooses among up, down, left, and right.
- The Q-network has two hidden layers of 128 units each.
- Experiences are stored in a replay buffer with a capacity of 10,000.
- The target network is synchronized every 100 training steps.
- Epsilon starts at 0.50, decays by 0.995 after each episode, and bottoms out at 0.05.
- Rewards are +100,000 for reaching the goal, -10 for reaching the episode step limit, and -1 per other move.

The window's HUD includes a WASD/reset hint, but the current training loop is agent-controlled and only handles the window-close event; manual keyboard control is not active while training.