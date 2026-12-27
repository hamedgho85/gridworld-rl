import numpy as np

from gridworld_rl.agents.q_learning import QLearningAgent
from gridworld_rl.envs.grid_world import GridWorldEnv
from gridworld_rl.evaluation.evaluate import evaluate_agent
from gridworld_rl.training.train import train_agent


def test_agent_save_and_load(tmp_path):
    """Test that saving and loading preserves the trained Q-table."""

    agent = QLearningAgent(seed=42)

    agent.q_table[0, 0, 1] = 5.0
    agent.epsilon = 0.25

    checkpoint = tmp_path / "agent.npz"

    agent.save(str(checkpoint))
    loaded_agent = QLearningAgent.load(str(checkpoint))

    assert np.array_equal(
        agent.q_table,
        loaded_agent.q_table,
    )

    assert loaded_agent.epsilon == agent.epsilon
    assert loaded_agent.grid_size == agent.grid_size
    assert loaded_agent.n_actions == agent.n_actions


def test_training_and_evaluation_pipeline():
    """Test the complete training and evaluation pipeline."""

    env = GridWorldEnv()

    try:
        agent = QLearningAgent(seed=42)

        history = train_agent(
            env=env,
            agent=agent,
            n_episodes=1000,
            max_steps_per_episode=100,
            seed=42,
        )

        assert len(history["episode_returns"]) == 1000
        assert len(history["success"]) == 1000
        assert agent.epsilon == agent.epsilon_min

        q_table_before_evaluation = agent.q_table.copy()

        results = evaluate_agent(
            env=env,
            agent=agent,
            n_episodes=20,
            max_steps_per_episode=100,
            seed=1000,
        )

        assert results["success_rate"] >= 90.0
        assert results["average_steps"] >= 8.0
        assert results["average_reward"] <= 3.0

        # Evaluation must not modify the learned Q-table.
        assert np.array_equal(
            q_table_before_evaluation,
            agent.q_table,
        )

    finally:
        env.close()
