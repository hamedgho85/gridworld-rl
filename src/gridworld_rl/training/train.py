from __future__ import annotations

import gymnasium as gym

from gridworld_rl.agents.q_learning import QLearningAgent


def train_agent(
    env: gym.Env,
    agent: QLearningAgent,
    n_episodes: int = 1000,
    max_steps_per_episode: int = 100,
    seed: int | None = 42,
) -> dict[str, list]:
    """
    Train a Q-Learning agent through environment interaction.

    Returns episode-level training metrics.
    """

    if n_episodes <= 0:
        raise ValueError("n_episodes must be positive.")

    if max_steps_per_episode <= 0:
        raise ValueError("max_steps_per_episode must be positive.")

    history = {
        "episode_returns": [],
        "episode_lengths": [],
        "success": [],
        "epsilon": [],
    }

    for episode in range(n_episodes):
        episode_seed = None if seed is None else seed + episode

        state, info = env.reset(seed=episode_seed)

        total_reward = 0.0
        episode_length = 0
        success = False

        for step in range(max_steps_per_episode):
            # 1. Select an action.
            action = agent.select_action(state, explore=True)

            # 2. Interact with the environment.
            next_state, reward, terminated, truncated, info = env.step(action)

            # 3. Update the Q-table.
            # Do not bootstrap after a true terminal state.
            agent.update(
                state=state,
                action=action,
                reward=reward,
                next_state=next_state,
                terminated=terminated,
            )

            total_reward += reward
            episode_length += 1

            state = next_state

            success = bool(info.get("is_success", False))

            # Apply an external time limit if needed.
            time_limit_reached = step + 1 == max_steps_per_episode

            if terminated or truncated or time_limit_reached:
                break

        # 4. Store episode metrics.
        history["episode_returns"].append(total_reward)
        history["episode_lengths"].append(episode_length)
        history["success"].append(success)

        # 5. Reduce exploration after each episode.
        agent.decay_epsilon()
        history["epsilon"].append(agent.epsilon)

    return history
