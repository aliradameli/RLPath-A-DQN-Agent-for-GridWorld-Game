
import pygame
from grid_world import GridWorld
from agent import DQNAgent
import random
import numpy as np
import torch


def train(env, agent, episodes=100000):
    max_steps = 500
    batch_size = 32

    epsilon = 0.50
    epsilon_min = 0.05
    epsilon_decay = 0.995

    training_step = 0

    for episode in range(episodes):
        env.reset()
        state = env.get_position()
        total_reward = 0

        for step in range(max_steps):
            # 1. Select action
            action = agent.select_action(state, epsilon)

            # 2. Execute action
            env.move(action)
            next_state = env.get_position()
            terminated = env.is_goal_reached()
            truncated = step == max_steps - 1 and not terminated

            # 3. Calculate reward outside the environment
            reward = calculate_reward(terminated, truncated)

            # 4. Store experience
            agent.replay_buffer.add(
                state,
                action,
                reward,
                next_state,
                terminated,
                truncated
            )

            # 5. Learn from replay buffer
            loss = agent.learn(batch_size=batch_size)

            training_step += 1

            # 6. Update target network periodically
            if training_step % 100 == 0:
                agent.update_target_network()

            state = next_state
            total_reward += reward

            yield

            if terminated or truncated:
                break

        # 7. Decay epsilon after each episode
        epsilon = max(
            epsilon_min,
            epsilon * epsilon_decay
        )

        if (episode + 1) % 500 == 0:
            print(
                f"Episode: {episode + 1}, "
                f"Reward: {total_reward:.1f}, "
                f"Epsilon: {epsilon:.3f}"
            )
def calculate_reward(terminated, truncated):
    if terminated:
        return 100000.0

    if truncated:
        return -10.0

    return -1.0

def main():
    game = GridWorld()
    agent = DQNAgent()
    training = train(game, agent)
    running = True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        if not running:
            break

        try:
            next(training)
        except StopIteration:
            break

        game.render()
        game.clock.tick(5)

    game.close()


if __name__ == "__main__":
    main()
