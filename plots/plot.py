import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def plot_inventory_levels(trajectory, save_path="plots/inventory_levels.png"):
    """plots inventory level over 365 days for the DQN agent"""
    days = np.arange(1, len(trajectory["inventory"]) + 1)
    inv = trajectory["inventory"]
    demand = trajectory["demand"]

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(days, inv, label="Inventory Level", color="steelblue", linewidth=1.5)
    ax.plot(days, demand, label="Daily Demand", color="salmon", linewidth=1, alpha=0.7, linestyle="--")
    ax.axhline(y=20, color="gray", linestyle=":", linewidth=1, label="Avg Demand (20)")
    ax.set_xlabel("Day")
    ax.set_ylabel("Units")
    ax.set_title("Inventory Levels vs Daily Demand (DQN Agent - 1 Episode)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved {save_path}")


def plot_daily_profit(trajectory, save_path="plots/daily_profit.png"):
    """plots the daily reward/profit over time"""
    days = np.arange(1, len(trajectory["profit"]) + 1)
    profits = trajectory["profit"]

    # rolling average to smooth it out a bit
    window = 14
    rolling_avg = np.convolve(profits, np.ones(window) / window, mode="valid")

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(days, profits, color="steelblue", alpha=0.4, label="Daily Profit")
    ax.plot(
        np.arange(window, len(profits) + 1),
        rolling_avg,
        color="navy",
        linewidth=2,
        label=f"{window}-day Rolling Avg",
    )
    ax.axhline(y=0, color="black", linewidth=0.8)
    ax.set_xlabel("Day")
    ax.set_ylabel("Profit (INR)")
    ax.set_title("Daily Profit - DQN Agent (1 Episode)")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved {save_path}")


def plot_training_curve(rewards_path="agent/training_rewards.npy", save_path="plots/training_curve.png"):
    """plots episode rewards during training to show learning progress"""
    if not os.path.exists(rewards_path):
        print(f"Training rewards not found at {rewards_path}, skipping.")
        return

    rewards = np.load(rewards_path)
    episodes = np.arange(1, len(rewards) + 1)

    window = max(1, len(rewards) // 30)
    rolling = np.convolve(rewards, np.ones(window) / window, mode="valid")

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(episodes, rewards, color="lightblue", linewidth=0.8, alpha=0.6, label="Episode Reward")
    ax.plot(
        np.arange(window, len(rewards) + 1),
        rolling,
        color="steelblue",
        linewidth=2,
        label=f"Rolling Avg ({window} eps)",
    )
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Reward")
    ax.set_title("DQN Training Curve")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved {save_path}")


def plot_policy_comparison(results, save_path="plots/policy_comparison.png"):
    """
    bar chart comparing fixed, threshold, and DQN policies.
    3 subplots: profit, stockouts, fill rate.
    """
    policies = list(results.keys())
    profits = [results[p]["mean_profit"] for p in policies]
    stockouts = [results[p]["mean_stockouts"] for p in policies]
    fill_rates = [results[p]["mean_fill_rate"] * 100 for p in policies]  # as percentage

    colors = ["#e07b54", "#f5c842", "#4a90d9"]

    fig, axes = plt.subplots(1, 3, figsize=(13, 5))

    # profit
    axes[0].bar(policies, profits, color=colors, edgecolor="black", linewidth=0.6)
    axes[0].set_title("Mean Total Profit (INR)")
    axes[0].set_ylabel("INR")
    axes[0].grid(True, axis="y", alpha=0.3)
    for i, v in enumerate(profits):
        axes[0].text(i, v + max(profits) * 0.01, f"{v:.0f}", ha="center", fontsize=9)

    # stockouts
    axes[1].bar(policies, stockouts, color=colors, edgecolor="black", linewidth=0.6)
    axes[1].set_title("Mean Stockout Days")
    axes[1].set_ylabel("Days")
    axes[1].grid(True, axis="y", alpha=0.3)
    for i, v in enumerate(stockouts):
        axes[1].text(i, v + max(stockouts) * 0.01, f"{v:.1f}", ha="center", fontsize=9)

    # fill rate
    axes[2].bar(policies, fill_rates, color=colors, edgecolor="black", linewidth=0.6)
    axes[2].set_title("Mean Fill Rate (%)")
    axes[2].set_ylabel("Fill Rate %")
    axes[2].set_ylim(0, 105)
    axes[2].grid(True, axis="y", alpha=0.3)
    for i, v in enumerate(fill_rates):
        axes[2].text(i, v + 0.5, f"{v:.1f}%", ha="center", fontsize=9)

    plt.suptitle("Policy Comparison: Fixed vs Threshold vs DQN Agent", fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {save_path}")


def plot_action_distribution(trajectory, save_path="plots/action_distribution.png"):
    """see what order quantities the DQN agent prefers"""
    actions = trajectory["action"]
    unique, counts = np.unique(actions, return_counts=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar([str(a) for a in unique], counts, color="steelblue", edgecolor="black", linewidth=0.6)
    ax.set_xlabel("Units Ordered")
    ax.set_ylabel("Number of Days")
    ax.set_title("DQN Agent Order Quantity Distribution (1 Episode)")
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved {save_path}")


if __name__ == "__main__":
    os.makedirs("plots", exist_ok=True)

    # try loading saved trajectory
    traj_path = "evaluation/trajectory.npy"
    if os.path.exists(traj_path):
        trajectory = np.load(traj_path, allow_pickle=True).item()
        plot_inventory_levels(trajectory)
        plot_daily_profit(trajectory)
        plot_action_distribution(trajectory)
    else:
        print(f"No trajectory found at {traj_path}. Run evaluate.py first.")

    plot_training_curve()
