import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.train import NumpyDQN
from env.inventory_env import InventoryEnv
from baselines.baselines import run_policy, fixed_order_policy, threshold_policy


def evaluate_dqn(model_path="agent/dqn_inventory", n_episodes=20, seed=42):
    model = NumpyDQN.load(model_path)
    env = InventoryEnv()

    all_profits = []
    all_stockouts = []
    all_avg_inv = []
    all_fill_rates = []

    trajectory = {"inventory": [], "profit": [], "demand": [], "action": []}

    np.random.seed(seed)

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        total_profit = 0
        total_stockouts = 0
        total_demand = 0
        total_filled = 0
        inventory_levels = []
        done = False

        while not done:
            q_vals = model.predict(obs)
            action = int(np.argmax(q_vals[0]))
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            total_profit += info["raw_reward"]
            total_stockouts += int(info["unmet_demand"] > 0)
            total_demand += info["demand"]
            total_filled += info["units_sold"]
            inventory_levels.append(info["inventory"])

            if ep == 0:
                trajectory["inventory"].append(info["inventory"])
                trajectory["profit"].append(info["raw_reward"])
                trajectory["demand"].append(info["demand"])
                trajectory["action"].append(action * 10)

        fill_rate = total_filled / total_demand if total_demand > 0 else 0
        all_profits.append(total_profit)
        all_stockouts.append(total_stockouts)
        all_avg_inv.append(np.mean(inventory_levels))
        all_fill_rates.append(fill_rate)

    stats = {
        "mean_profit": np.mean(all_profits),
        "std_profit": np.std(all_profits),
        "mean_stockouts": np.mean(all_stockouts),
        "mean_avg_inventory": np.mean(all_avg_inv),
        "mean_fill_rate": np.mean(all_fill_rates),
    }

    return stats, trajectory


def compare_all(model_path="agent/dqn_inventory"):
    env = InventoryEnv()

    print("Evaluating all policies over 20 episodes each...\n")

    fixed_stats = run_policy(env, fixed_order_policy, n_episodes=20)
    thresh_stats = run_policy(env, threshold_policy, n_episodes=20)
    dqn_stats, trajectory = evaluate_dqn(model_path, n_episodes=20)

    results = {
        "Fixed Order": fixed_stats,
        "Threshold": thresh_stats,
        "DQN Agent": dqn_stats,
    }

    header = f"{'Policy':<15} {'Profit':>12} {'Stockouts':>12} {'Avg Inv':>10} {'Fill Rate':>10}"
    print(header)
    print("-" * len(header))
    for name, stats in results.items():
        print(
            f"{name:<15} "
            f"{stats['mean_profit']:>12.1f} "
            f"{stats['mean_stockouts']:>12.1f} "
            f"{stats['mean_avg_inventory']:>10.1f} "
            f"{stats['mean_fill_rate']:>10.3f}"
        )

    return results, trajectory


if __name__ == "__main__":
    results, trajectory = compare_all()
    np.save("evaluation/trajectory.npy", trajectory)
