from __future__ import annotations

import json
from pathlib import Path

from gridworld_rl.agents.q_learning import QLearningAgent
from gridworld_rl.envs.grid_world import GridWorldEnv
from gridworld_rl.evaluation.evaluate import evaluate_agent
from gridworld_rl.training.train import train_agent
from gridworld_rl.visualization.plot_policy import plot_policy
from gridworld_rl.visualization.plot_training import plot_training_curves


def main() -> None:

    # Experiment configuration
    n_episodes = 1000
    max_steps = 100
    seed = 42

    results_dir = Path("results")
    checkpoints_dir = results_dir / "checkpoints"
    reports_dir = results_dir / "reports"
    figures_dir = results_dir / "figures"

    for directory in (
        checkpoints_dir,
        reports_dir,
        figures_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    env = GridWorldEnv()

    try:
        # 1. Initialize agent
        agent = QLearningAgent(seed=seed)

        # 2. Train agent
        print("\n========== TRAINING ==========")

        history = train_agent(
            env=env,
            agent=agent,
            n_episodes=n_episodes,
            max_steps_per_episode=max_steps,
            seed=seed,
        )

        training_success_rate = sum(history["success"]) / len(history["success"]) * 100

        print(f"Episodes: {n_episodes}")
        print(f"Training success rate: {training_success_rate:.1f}%")
        print(f"Final epsilon: {agent.epsilon:.4f}")

        # 3. Save trained agent
        checkpoint_path = checkpoints_dir / "q_learning_agent.npz"
        agent.save(str(checkpoint_path))

        print(f"\nModel saved: {checkpoint_path}")

        # 4. Generate visualizations
        plot_training_curves(
            history,
            save_dir=figures_dir,
        )

        plot_policy(
            agent,
            save_path=figures_dir / "policy_map.png",
        )

        print("Training visualizations saved.")

        # 5. Load trained agent
        loaded_agent = QLearningAgent.load(str(checkpoint_path))

        # 6. Evaluate loaded agent
        print("\n========== EVALUATION ==========")

        evaluation_results = evaluate_agent(
            env=env,
            agent=loaded_agent,
            n_episodes=100,
            max_steps_per_episode=max_steps,
            seed=1000,
        )

        for metric, value in evaluation_results.items():
            print(f"{metric}: {value:.2f}")

        # 7. Save experiment report
        report = {
            "configuration": {
                "algorithm": "Q-Learning",
                "environment": "GridWorld 5x5",
                "training_episodes": n_episodes,
                "evaluation_episodes": 100,
                "max_steps_per_episode": max_steps,
                "seed": seed,
                "learning_rate": agent.learning_rate,
                "discount_factor": agent.discount_factor,
                "epsilon_decay": agent.epsilon_decay,
            },
            "training": {
                "success_rate": training_success_rate,
                "final_epsilon": agent.epsilon,
            },
            "evaluation": evaluation_results,
        }

        report_path = reports_dir / "experiment_report.json"

        with report_path.open("w", encoding="utf-8") as file:
            json.dump(report, file, indent=4)

        print(f"\nExperiment report saved: {report_path}")
        print("\nExperiment completed successfully!")

    finally:
        env.close()


if __name__ == "__main__":
    main()
