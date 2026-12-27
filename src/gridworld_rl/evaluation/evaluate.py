from __future__ import annotations

import gymnasium as gym

from gridworld_rl.agents.q_learning import QLearningAgent


def evaluate_agent(
    env: gym.Env,
    agent: QLearningAgent,
    n_episodes: int = 100,
    max_steps_per_episode: int = 100,
    seed: int = 1000,
) -> dict[str, float]:
    """
    Evaluate a trained agent without exploration or learning.

    The Q-table and epsilon are not modified.
    """

    if n_episodes <= 0:
        raise ValueError("n_episodes must be positive.")

    if max_steps_per_episode <= 0:
        raise ValueError("max_steps_per_episode must be positive.")

    total_rewards = []
    episode_lengths = []
    successes = []

    for episode in range(n_episodes):
        state, info = env.reset(seed=seed + episode)

        total_reward = 0.0
        episode_length = 0
        success = False

        for _ in range(max_steps_per_episode):
            # Select the greedy action without exploration.
            row, col = (int(value) for value in state)
            action = int(agent.q_table[row, col].argmax())

            next_state, reward, terminated, truncated, info = env.step(action)

            total_reward += reward
            episode_length += 1
            state = next_state

            success = bool(info.get("is_success", False))

            if terminated or truncated:
                break

        total_rewards.append(total_reward)
        episode_lengths.append(episode_length)
        successes.append(success)

    return {
        "success_rate": sum(successes) / n_episodes * 100,
        "average_reward": sum(total_rewards) / n_episodes,
        "average_steps": sum(episode_lengths) / n_episodes,
    }
