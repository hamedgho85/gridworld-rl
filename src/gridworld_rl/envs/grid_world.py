
from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces


class GridWorldEnv(gym.Env):
    """
    A deterministic 5x5 GridWorld environment.

    Observation:
        Agent position: [row, col]

    Actions:
        0: Up
        1: Down
        2: Left
        3: Right

    Rewards:
        Normal step: -1
        Collision: -5
        Reaching goal: +10
    """

    metadata = {
        "render_modes": ["ansi", "rgb_array"],
        "render_fps": 4,
    }

    GRID_SIZE = 5

    START_POSITION = (0, 0)
    GOAL_POSITION = (4, 4)

    OBSTACLES = frozenset({
        (1, 1),
        (1, 2),
        (2, 3),
        (3, 1),
    })

    ACTIONS = {
        0: (-1, 0),  # Up
        1: (1, 0),   # Down
        2: (0, -1),  # Left
        3: (0, 1),   # Right
    }

    STEP_REWARD = -1.0
    COLLISION_REWARD = -5.0
    GOAL_REWARD = 10.0

    def __init__(self, render_mode: str | None = None):
        super().__init__()

        if render_mode not in (None, "ansi", "rgb_array"):
            raise ValueError(
                f"Unsupported render mode: {render_mode}"
            )

        self.render_mode = render_mode

        self.action_space = spaces.Discrete(4)

        self.observation_space = spaces.MultiDiscrete(
            [self.GRID_SIZE, self.GRID_SIZE]
        )

        self.agent_position = self.START_POSITION
        self._episode_ended = False

    def _get_obs(self) -> np.ndarray:
        return np.array(
            self.agent_position,
            dtype=np.int64,
        )

    def _get_info(self) -> dict:
        return {
            "position": self.agent_position,
            "is_success": (
                self.agent_position == self.GOAL_POSITION
            ),
        }

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[np.ndarray, dict]:

        super().reset(seed=seed)

        self.agent_position = self.START_POSITION
        self._episode_ended = False

        return self._get_obs(), self._get_info()

    def step(
        self,
        action: int,
    ) -> tuple[np.ndarray, float, bool, bool, dict]:

        if self._episode_ended:
            raise RuntimeError(
                "Episode has ended. Call reset() before step()."
            )

        if not self.action_space.contains(action):
            raise ValueError(
                f"Invalid action: {action}"
            )

        row, col = self.agent_position

        delta_row, delta_col = self.ACTIONS[int(action)]

        next_position = (
            row + delta_row,
            col + delta_col,
        )

        next_row, next_col = next_position

        out_of_bounds = not (
            0 <= next_row < self.GRID_SIZE
            and 0 <= next_col < self.GRID_SIZE
        )

        if out_of_bounds or next_position in self.OBSTACLES:
            reward = self.COLLISION_REWARD

        else:
            self.agent_position = next_position
            reward = self.STEP_REWARD

        terminated = (
            self.agent_position == self.GOAL_POSITION
        )

        truncated = False

        if terminated:
            reward = self.GOAL_REWARD

        self._episode_ended = terminated

        return (
            self._get_obs(),
            reward,
            terminated,
            truncated,
            self._get_info(),
        )

    def render(self):

        if self.render_mode is None:
            return None

        if self.render_mode == "ansi":

            symbols = []

            for row in range(self.GRID_SIZE):

                current_row = []

                for col in range(self.GRID_SIZE):

                    position = (row, col)

                    if position == self.agent_position:
                        symbol = "A"

                    elif position == self.GOAL_POSITION:
                        symbol = "G"

                    elif position == self.START_POSITION:
                        symbol = "S"

                    elif position in self.OBSTACLES:
                        symbol = "#"

                    else:
                        symbol = "."

                    current_row.append(symbol)

                symbols.append(" ".join(current_row))

            return "\n".join(symbols)

        if self.render_mode == "rgb_array":
            return self._render_rgb_array()

    def _render_rgb_array(self) -> np.ndarray:

        cell_size = 80
        image_size = self.GRID_SIZE * cell_size

        image = np.full(
            (image_size, image_size, 3),
            fill_value=255,
            dtype=np.uint8,
        )

        colors = {
            "free": (235, 235, 235),
            "obstacle": (55, 55, 65),
            "start": (60, 160, 90),
            "goal": (60, 160, 90),
            "agent": (40, 100, 220),
            "grid": (180, 180, 180),
        }

        for row in range(self.GRID_SIZE):

            for col in range(self.GRID_SIZE):

                position = (row, col)

                color = colors["free"]

                if position in self.OBSTACLES:
                    color = colors["obstacle"]

                elif position == self.START_POSITION:
                    color = colors["start"]

                elif position == self.GOAL_POSITION:
                    color = colors["goal"]

                if position == self.agent_position:
                    color = colors["agent"]

                y1 = row * cell_size
                x1 = col * cell_size

                y2 = y1 + cell_size
                x2 = x1 + cell_size

                image[y1:y2, x1:x2] = color

                image[y1:y1 + 2, x1:x2] = colors["grid"]
                image[y1:y2, x1:x1 + 2] = colors["grid"]

        return image

    def close(self):
        pass
