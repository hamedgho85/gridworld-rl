from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from gridworld_rl.agents.q_learning import QLearningAgent
from gridworld_rl.envs.grid_world import GridWorldEnv

ACTION_ARROWS = {
    0: (0, 0.3),  # Up
    1: (0, -0.3),  # Down
    2: (-0.3, 0),  # Left
    3: (0.3, 0),  # Right
}


def plot_policy(
    agent: QLearningAgent,
    save_path: str | Path = "results/figures/policy_map.png",
) -> Path:
    """
    Visualize the greedy policy learned by a Q-Learning agent.
    """

    grid_size = agent.grid_size
    rows, cols = grid_size

    fig, ax = plt.subplots(figsize=(8, 8))

    obstacles = GridWorldEnv.OBSTACLES
    start = GridWorldEnv.START_POSITION
    goal = GridWorldEnv.GOAL_POSITION

    for row in range(rows):
        for col in range(cols):
            position = (row, col)

            if position in obstacles:
                face_color = "dimgray"
            elif position == start:
                face_color = "lightgreen"
            elif position == goal:
                face_color = "gold"
            else:
                face_color = "white"

            ax.add_patch(
                Rectangle(
                    (col, rows - 1 - row),
                    1,
                    1,
                    facecolor=face_color,
                    edgecolor="black",
                    linewidth=1.5,
                )
            )

            if position == start:
                ax.text(
                    col + 0.5,
                    rows - 1 - row + 0.5,
                    "S",
                    ha="center",
                    va="center",
                    fontsize=18,
                    fontweight="bold",
                )

            elif position == goal:
                ax.text(
                    col + 0.5,
                    rows - 1 - row + 0.5,
                    "G",
                    ha="center",
                    va="center",
                    fontsize=18,
                    fontweight="bold",
                )

            elif position in obstacles:
                ax.text(
                    col + 0.5,
                    rows - 1 - row + 0.5,
                    "#",
                    ha="center",
                    va="center",
                    fontsize=18,
                    color="white",
                )

            else:
                action = int(agent.q_table[row, col].argmax())
                dx, dy = ACTION_ARROWS[action]

                ax.arrow(
                    col + 0.5,
                    rows - 1 - row + 0.5,
                    dx,
                    dy,
                    head_width=0.15,
                    head_length=0.12,
                    fc="royalblue",
                    ec="royalblue",
                    linewidth=2,
                    length_includes_head=True,
                )

    ax.set_xlim(0, cols)
    ax.set_ylim(0, rows)
    ax.set_xticks(range(cols + 1))
    ax.set_yticks(range(rows + 1))
    ax.set_aspect("equal")
    ax.grid(False)

    ax.set_xticklabels([])
    ax.set_yticklabels([])

    ax.set_title(
        "Learned Greedy Policy - Q-Learning",
        fontsize=14,
        fontweight="bold",
    )

    output_path = Path(save_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)

    return output_path
