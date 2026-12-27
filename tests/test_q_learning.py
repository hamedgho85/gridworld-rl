import numpy as np
import pytest

from gridworld_rl.agents.q_learning import QLearningAgent


def test_q_table_initialization():
    agent = QLearningAgent(seed=42)

    assert agent.q_table.shape == (5, 5, 4)
    assert np.all(agent.q_table == 0.0)


def test_select_action_returns_valid_action():
    agent = QLearningAgent(seed=42)

    action = agent.select_action((0, 0))

    assert action in range(4)


def test_greedy_action_selects_highest_q_value():
    agent = QLearningAgent(seed=42)

    agent.q_table[0, 0] = [1.0, 2.0, 3.0, 5.0]

    action = agent.select_action((0, 0), explore=False)

    assert action == 3


def test_q_learning_update_non_terminal():
    agent = QLearningAgent(
        learning_rate=0.1,
        discount_factor=0.99,
        seed=42,
    )

    agent.q_table[0, 1] = [1.0, 2.0, 3.0, 5.0]

    td_error = agent.update(
        state=(0, 0),
        action=3,
        reward=-1.0,
        next_state=(0, 1),
        terminated=False,
    )

    expected_q_value = 0.395

    assert agent.q_table[0, 0, 3] == pytest.approx(expected_q_value)
    assert td_error == pytest.approx(3.95)


def test_q_learning_update_terminal():
    agent = QLearningAgent(
        learning_rate=0.1,
        discount_factor=0.99,
        seed=42,
    )

    agent.q_table[4, 4] = [100.0, 200.0, 300.0, 400.0]

    agent.update(
        state=(4, 3),
        action=3,
        reward=10.0,
        next_state=(4, 4),
        terminated=True,
    )

    assert agent.q_table[4, 3, 3] == pytest.approx(1.0)


def test_epsilon_decay():
    agent = QLearningAgent(
        epsilon=1.0,
        epsilon_min=0.1,
        epsilon_decay=0.5,
        seed=42,
    )

    agent.decay_epsilon()

    assert agent.epsilon == pytest.approx(0.5)


def test_epsilon_does_not_go_below_minimum():
    agent = QLearningAgent(
        epsilon=0.2,
        epsilon_min=0.1,
        epsilon_decay=0.5,
        seed=42,
    )

    agent.decay_epsilon()

    assert agent.epsilon == pytest.approx(0.1)


def test_invalid_state_raises_error():
    agent = QLearningAgent(seed=42)

    with pytest.raises(ValueError):
        agent.select_action((5, 0))


def test_invalid_action_raises_error():
    agent = QLearningAgent(seed=42)

    with pytest.raises(ValueError):
        agent.update(
            state=(0, 0),
            action=4,
            reward=-1.0,
            next_state=(0, 1),
            terminated=False,
        )


def test_invalid_learning_rate_raises_error():
    with pytest.raises(ValueError):
        QLearningAgent(learning_rate=1.5)
