import numpy as np
import pytest

from gridworld_rl.envs import GridWorldEnv


@pytest.fixture
def env():
    """Create a fresh GridWorld environment for each test."""
    environment = GridWorldEnv(render_mode="ansi")
    yield environment
    environment.close()


def test_reset_returns_initial_observation(env):
    obs, info = env.reset(seed=42)

    np.testing.assert_array_equal(obs, [0, 0])

    assert env.observation_space.contains(obs)
    assert info["position"] == (0, 0)
    assert info["is_success"] is False


def test_move_right(env):
    env.reset(seed=42)

    obs, reward, terminated, truncated, info = env.step(3)

    np.testing.assert_array_equal(obs, [0, 1])

    assert reward == -1.0
    assert terminated is False
    assert truncated is False
    assert info["position"] == (0, 1)


def test_boundary_collision(env):
    env.reset(seed=42)

    obs, reward, terminated, truncated, _info = env.step(0)

    np.testing.assert_array_equal(obs, [0, 0])

    assert reward == -5.0
    assert terminated is False
    assert truncated is False


def test_obstacle_collision(env):
    env.reset(seed=42)

    # Move down to (1, 0)
    env.step(1)

    # Attempt to move right into obstacle (1, 1)
    obs, reward, terminated, truncated, _info = env.step(3)

    np.testing.assert_array_equal(obs, [1, 0])

    assert reward == -5.0
    assert terminated is False
    assert truncated is False


def test_reaching_goal_terminates_episode(env):
    env.reset(seed=42)

    # Move right four times, then down four times.
    actions = [3, 3, 3, 3, 1, 1, 1, 1]

    for action in actions:
        obs, reward, terminated, truncated, info = env.step(action)

    np.testing.assert_array_equal(obs, [4, 4])

    assert reward == 10.0
    assert terminated is True
    assert truncated is False
    assert info["is_success"] is True


def test_step_after_termination_raises_error(env):
    env.reset(seed=42)

    actions = [3, 3, 3, 3, 1, 1, 1, 1]

    for action in actions:
        _, _, terminated, _, _ = env.step(action)

    assert terminated is True

    with pytest.raises(RuntimeError):
        env.step(0)


def test_reset_after_termination_starts_new_episode(env):
    env.reset(seed=42)

    actions = [3, 3, 3, 3, 1, 1, 1, 1]

    for action in actions:
        env.step(action)

    obs, info = env.reset(seed=123)

    np.testing.assert_array_equal(obs, [0, 0])

    assert info["is_success"] is False
    assert env._episode_ended is False


def test_invalid_action_raises_error(env):
    env.reset(seed=42)

    with pytest.raises(ValueError):
        env.step(5)


def test_ansi_render_returns_string(env):
    env.reset(seed=42)

    rendered_grid = env.render()

    assert isinstance(rendered_grid, str)
    assert "A" in rendered_grid
    assert "G" in rendered_grid
    assert "#" in rendered_grid


def test_rgb_render_returns_valid_image():
    rgb_env = GridWorldEnv(render_mode="rgb_array")

    try:
        rgb_env.reset(seed=42)
        image = rgb_env.render()

        assert isinstance(image, np.ndarray)
        assert image.shape == (400, 400, 3)
        assert image.dtype == np.uint8

    finally:
        rgb_env.close()
