from __future__ import annotations

import numpy as np


class QLearningAgent:
    """
    A tabular Q-Learning agent for discrete environments.

    The agent learns action values using the Q-Learning
    update rule and an epsilon-greedy exploration strategy.
    """

    def __init__(
        self,
        grid_size: tuple[int, int] = (5, 5),
        n_actions: int = 4,
        learning_rate: float = 0.1,
        discount_factor: float = 0.99,
        epsilon: float = 1.0,
        epsilon_min: float = 0.01,
        epsilon_decay: float = 0.995,
        seed: int | None = None,
    ) -> None:

        if learning_rate <= 0 or learning_rate > 1:
            raise ValueError("learning_rate must be in (0, 1].")

        if discount_factor < 0 or discount_factor > 1:
            raise ValueError("discount_factor must be in [0, 1].")

        if epsilon < 0 or epsilon > 1:
            raise ValueError("epsilon must be in [0, 1].")

        if epsilon_min < 0 or epsilon_min > epsilon:
            raise ValueError("epsilon_min must be in [0, epsilon].")

        if epsilon_decay <= 0 or epsilon_decay > 1:
            raise ValueError("epsilon_decay must be in (0, 1].")

        if n_actions <= 0:
            raise ValueError("n_actions must be positive.")

        if len(grid_size) != 2 or any(size <= 0 for size in grid_size):
            raise ValueError("grid_size must contain two positive integers.")

        self.grid_size = grid_size
        self.n_actions = n_actions

        self.learning_rate = learning_rate
        self.discount_factor = discount_factor

        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        self.rng = np.random.default_rng(seed)

        # Q-table: rows x columns x actions
        self.q_table = np.zeros(
            (*self.grid_size, self.n_actions),
            dtype=np.float64,
        )

    def _state_to_index(
        self,
        state: np.ndarray | tuple[int, int],
    ) -> tuple[int, int]:
        """Convert an observation into a valid Q-table index."""

        state_array = np.asarray(state)

        if state_array.shape != (2,):
            raise ValueError("State must contain exactly two values.")

        if not np.issubdtype(state_array.dtype, np.integer):
            raise ValueError("State values must be integers.")

        row, col = (int(value) for value in state_array)

        if not (0 <= row < self.grid_size[0]):
            raise ValueError("State row is outside the grid.")

        if not (0 <= col < self.grid_size[1]):
            raise ValueError("State column is outside the grid.")

        return row, col

    def get_greedy_action(
        self,
        state: np.ndarray | tuple[int, int],
    ) -> int:
        """Select an action with the highest estimated Q-value."""

        state_index = self._state_to_index(state)
        action_values = self.q_table[state_index]

        # Randomly break ties between equally valued actions.
        best_actions = np.flatnonzero(np.isclose(action_values, np.max(action_values)))

        return int(self.rng.choice(best_actions))

    def select_action(
        self,
        state: np.ndarray | tuple[int, int],
        explore: bool = True,
    ) -> int:
        """Select an action using the epsilon-greedy strategy."""

        # Validate state before selecting any action.
        self._state_to_index(state)

        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))

        return self.get_greedy_action(state)

    def update(
        self,
        state: np.ndarray | tuple[int, int],
        action: int,
        reward: float,
        next_state: np.ndarray | tuple[int, int],
        terminated: bool,
    ) -> float:
        """Update the Q-table using the Q-Learning rule."""

        state_index = self._state_to_index(state)
        next_state_index = self._state_to_index(next_state)

        if not isinstance(action, (int, np.integer)):
            raise TypeError("Action must be an integer.")

        if not 0 <= action < self.n_actions:
            raise ValueError("Action is outside the action space.")

        current_q = self.q_table[state_index][action]

        if terminated:
            target = reward
        else:
            best_next_q = np.max(self.q_table[next_state_index])
            target = reward + self.discount_factor * best_next_q

        td_error = target - current_q

        self.q_table[state_index][action] += self.learning_rate * td_error

        return float(td_error)

    def decay_epsilon(self) -> None:
        """Reduce exploration after an episode."""

        self.epsilon = max(
            self.epsilon_min,
            self.epsilon * self.epsilon_decay,
        )

    def save(self, path: str = "results/checkpoints/q_learning_agent.npz") -> None:
        """Save the Q-table and agent hyperparameters."""

        from pathlib import Path

        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        np.savez_compressed(
            output_path,
            q_table=self.q_table,
            grid_size=np.asarray(self.grid_size),
            n_actions=self.n_actions,
            learning_rate=self.learning_rate,
            discount_factor=self.discount_factor,
            epsilon=self.epsilon,
            epsilon_min=self.epsilon_min,
            epsilon_decay=self.epsilon_decay,
        )

    @classmethod
    def load(cls, path: str) -> QLearningAgent:
        """Load a saved agent and restore its Q-table and hyperparameters."""

        with np.load(path, allow_pickle=False) as data:
            agent = cls(
                grid_size=tuple(int(x) for x in data["grid_size"]),
                n_actions=int(data["n_actions"].item()),
                learning_rate=float(data["learning_rate"].item()),
                discount_factor=float(data["discount_factor"].item()),
                epsilon=float(data["epsilon"].item()),
                epsilon_min=float(data["epsilon_min"].item()),
                epsilon_decay=float(data["epsilon_decay"].item()),
            )

            saved_q_table = data["q_table"]

            if saved_q_table.shape != agent.q_table.shape:
                raise ValueError("Saved Q-table has an incompatible shape.")

            agent.q_table = saved_q_table.copy()

        return agent
