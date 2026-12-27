# GridWorld RL

A custom GridWorld environment built with Gymnasium to implement and evaluate tabular Q-Learning.

This project provides a small, reproducible reinforcement learning pipeline, including environment design, agent implementation, training, evaluation, visualization, checkpoint saving/loading, and automated tests.

## Project Overview

The agent learns to navigate a 5×5 grid from a fixed starting position to a goal while avoiding obstacles.

- **Environment:** Custom Gymnasium environment
- **Algorithm:** Tabular Q-Learning
- **State space:** 5 × 5 discrete grid
- **Action space:** 4 discrete actions
- **Training:** Epsilon-greedy exploration
- **Evaluation:** Greedy policy
- **Visualization:** Training curves and learned policy

## Environment Design

| Parameter | Value |
|---|---|
| Grid size | 5 × 5 |
| Start position | (0, 0) |
| Goal position | (4, 4) |
| Actions | Up, Down, Left, Right |
| Step reward | -1 |
| Collision reward | -5 |
| Goal reward | +10 |
| Obstacles | 4 fixed cells |

The environment is deterministic. The agent receives a negative reward for each movement, an additional penalty for collisions, and a positive reward for reaching the goal.

## Q-Learning

The agent uses the tabular Q-Learning algorithm to estimate the expected future return of taking an action in a given state.

The update rule is:

\[
Q(s,a) \leftarrow Q(s,a) + \alpha
\left[r+\gamma\max_{a'}Q(s',a')-Q(s,a)\right]
\]

Where:

- \(Q(s,a)\): Current action-value estimate
- \(\alpha\): Learning rate
- \(\gamma\): Discount factor
- \(r\): Immediate reward
- \(s'\): Next state

The agent uses an epsilon-greedy policy to balance exploration and exploitation during training.

## Project Structure

```text
gridworld-rl/
├── examples/
│   └── run_experiment.py
├── results/
│   ├── checkpoints/
│   ├── figures/
│   └── reports/
├── src/
│   └── gridworld_rl/
│       ├── agents/
│       │   └── q_learning.py
│       ├── envs/
│       │   └── grid_world.py
│       ├── evaluation/
│       │   └── evaluate.py
│       ├── training/
│       │   └── train.py
│       └── visualization/
│           ├── plot_policy.py
│           └── plot_training.py
├── tests/
├── docs/
├── configs/
├── pyproject.toml
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/hamedgho85/gridworld-rl.git
cd gridworld-rl
```

Create a virtual environment:

```bash
python -m venv .venv
```

Install the project and development dependencies:

```bash
python -m pip install -e ".[dev]"
```

## Run the Experiment

Run the complete experiment:

```bash
python examples/run_experiment.py
```

The experiment runs training and evaluation, saves the learned Q-table, generates visualizations, and produces a JSON report.

## Results

### Training

The agent was trained for 1,000 episodes.

| Metric | Result |
|---|---:|
| Training episodes | 1,000 |
| Training success rate | 99.2% |
| Final epsilon | 0.01 |
| Average reward (last 100 episodes) | 2.79 |
| Average steps (last 100 episodes) | 8.09 |

### Evaluation

The trained agent was evaluated over 100 episodes using a greedy policy.

| Metric | Result |
|---|---:|
| Evaluation episodes | 100 |
| Success rate | 100% |
| Average reward | 3.0 |
| Average steps | 8.0 |

The shortest possible path from the starting position to the goal requires 8 steps. The evaluated policy achieved this path length in all 100 evaluation episodes.

### Visualizations


#### 1. Learned Policy

The greedy policy learned by the Q-Learning agent.

![Learned Policy](results/figures/policy_map.png)

#### 2. Training Returns

Episode returns during training, including the moving average.

![Training Returns](results/figures/training_returns.png)

#### 3. Training Success Rate

Rolling success rate during training.

![Training Success Rate](results/figures/training_success_rate.png)

#### 4. Epsilon Decay

Exploration rate reduction throughout training.

![Epsilon Decay](results/figures/epsilon_decay.png)



## Testing

Run the automated test suite:

```bash
python -m pytest -v
```

The test suite covers:

- Environment behavior
- Agent initialization and action selection
- Q-value updates
- Epsilon decay
- Checkpoint saving and loading
- Training and evaluation integration

Current test result: **22 passed**.

## Code Quality

Run Ruff linting:

```bash
python -m ruff check .
```

Check code formatting:

```bash
python -m ruff format --check .
```

## Limitations

This project currently uses:

- A fixed deterministic grid
- A single starting position and goal
- A discrete state and action space
- A tabular Q-Learning approach

Therefore, the learned policy is specific to this environment and does not demonstrate generalization to unseen maps or continuous robotic control tasks.

## Future Work

Potential extensions include:

- Randomized starting positions and goal locations
- Multiple environment configurations
- Comparison with SARSA and other tabular RL algorithms
- Deep Q-Networks (DQN)
- More comprehensive evaluation across different seeds and maps
- Extension toward simulated robotic navigation and control

## Author

**Hamed Ghorbani**

GitHub: [hamedgho85](https://github.com/hamedgho85)