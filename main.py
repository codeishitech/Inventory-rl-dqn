"""
main.py - entry point for the inventory RL project.
run this to train DQN, evaluate all policies, and generate all plots.
"""

import os
import sys
import numpy as np

# add root to path so relative imports work
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from agent.train import train_dqn
from evaluation.evaluate import compare_all
from plots.plot import (
    plot_inventory_levels,
    plot_daily_profit,
    plot_training_curve,
    plot_policy_comparison,
    plot_action_distribution,
)


def main():
    os.makedirs("agent", exist_ok=True)
    os.makedirs("evaluation", exist_ok=True)
    os.makedirs("plots", exist_ok=True)

    # step 1: train the DQN agent
    print("=" * 50)
    print("STEP 1: Training DQN Agent")
    print("=" * 50)
    model, episode_rewards = train_dqn(
        total_timesteps=200_000,
        save_path="agent/dqn_inventory",
    )
    np.save("agent/training_rewards.npy", np.array(episode_rewards))
    print(f"Training complete. Ran {len(episode_rewards)} episodes.\n")

    # step 2: evaluate and compare all policies
    print("=" * 50)
    print("STEP 2: Evaluating Policies")
    print("=" * 50)
    results, trajectory = compare_all(model_path="agent/dqn_inventory")
    np.save("evaluation/trajectory.npy", trajectory)
    print()

    # step 3: generate all plots
    print("=" * 50)
    print("STEP 3: Generating Plots")
    print("=" * 50)
    plot_inventory_levels(trajectory)
    plot_daily_profit(trajectory)
    plot_training_curve()
    plot_policy_comparison(results)
    plot_action_distribution(trajectory)

    print("\nAll done. Plots saved in ./plots/")


if __name__ == "__main__":
    main()
