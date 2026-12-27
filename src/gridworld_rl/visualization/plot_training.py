from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_training_curves(
    history: dict[str, list],
    save_dir: str | Path = "results/figures",
    window: int = 50,
) -> list[Path]:
    """
    Plot training return, moving average, success rate,
    and epsilon decay.
    """

    if window <= 0:
        raise ValueError("window must be positive.")

    required_keys = {
        "episode_returns",
        "episode_lengths",
        "success",
        "epsilon",
    }

    missing_keys = required_keys.difference(history)

    if missing_keys:
        raise ValueError(f"Missing history keys: {sorted(missing_keys)}")

    returns = np.asarray(history["episode_returns"], dtype=float)
    epsilons = np.asarray(history["epsilon"], dtype=float)
    successes = np.asarray(history["success"], dtype=float)

    if len(returns) == 0:
        raise ValueError("Training history is empty.")

    if not (len(returns) == len(epsilons) == len(successes)):
        raise ValueError("History arrays must have equal lengths.")

    episodes = np.arange(1, len(returns) + 1)

    output_dir = Path(save_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    saved_paths = []

    # 1. Episode Return and Moving Average
    moving_average = np.convolve(
        returns,
        np.ones(window) / window,
        mode="valid",
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(
        episodes,
        returns,
        alpha=0.3,
        label="Episode Return",
    )

    ax.plot(
        episodes[window - 1 :],
        moving_average,
        linewidth=2,
        label=f"Moving Average ({window} episodes)",
    )

    ax.set_xlabel("Episode")
    ax.set_ylabel("Return")
    ax.set_title("Training Returns")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    path = output_dir / "training_returns.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    saved_paths.append(path)

    # 2. Success Rate (Moving Average)
    success_rate = (
        np.convolve(
            successes,
            np.ones(window) / window,
            mode="valid",
        )
        * 100
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(
        episodes[window - 1 :],
        success_rate,
        linewidth=2,
        label=f"Success Rate ({window}-episode window)",
    )

    ax.set_xlabel("Episode")
    ax.set_ylabel("Success Rate (%)")
    ax.set_ylim(-5, 105)
    ax.set_title("Training Success Rate")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    path = output_dir / "training_success_rate.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    saved_paths.append(path)

    # 3. Epsilon Decay
    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(
        episodes,
        epsilons,
        linewidth=2,
        label="Epsilon",
    )

    ax.set_xlabel("Episode")
    ax.set_ylabel("Epsilon")
    ax.set_title("Exploration Decay")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    path = output_dir / "epsilon_decay.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    saved_paths.append(path)

    return saved_paths
