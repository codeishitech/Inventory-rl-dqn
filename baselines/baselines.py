import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from env.inventory_env import InventoryEnv


def run_policy(env, policy_fn, n_episodes=20, seed=42):
    """
    runs a given policy for n episodes and returns aggregated stats.
    uses raw_reward from info dict so numbers are in INR, not normalized.
    """
    np.random.seed(seed)

    all_profits = []
    all_stockouts = []
    all_avg_inv = []
    all_fill_rates = []

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        total_profit = 0
        total_stockouts = 0
        total_demand = 0
        total_filled = 0
        inventory_levels = []
        done = False

        while not done:
            inv_level = int(obs[0] * env.max_inventory)
            action = policy_fn(inv_level)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            total_profit += info["raw_reward"]
            total_stockouts += int(info["unmet_demand"] > 0)
            total_demand += info["demand"]
            total_filled += info["units_sold"]
            inventory_levels.append(info["inventory"])

        fill_rate = total_filled / total_demand if total_demand > 0 else 0
        all_profits.append(total_profit)
        all_stockouts.append(total_stockouts)
        all_avg_inv.append(np.mean(inventory_levels))
        all_fill_rates.append(fill_rate)

    return {
        "mean_profit": np.mean(all_profits),
        "std_profit": np.std(all_profits),
        "mean_stockouts": np.mean(all_stockouts),
        "mean_avg_inventory": np.mean(all_avg_inv),
        "mean_fill_rate": np.mean(all_fill_rates),
    }


def fixed_order_policy(inv_level, units=30):
    return units // 10


def threshold_policy(inv_level, threshold=20, order_qty=50):
    if inv_level < threshold:
        return order_qty // 10
    return 0


if __name__ == "__main__":
    env = InventoryEnv()

    print("Fixed Order Policy (30 units/day):")
    s = run_policy(env, fixed_order_policy, n_episodes=20)
    print(f"  Profit: {s['mean_profit']:.1f} | Stockouts: {s['mean_stockouts']:.1f} | Fill Rate: {s['mean_fill_rate']:.3f}\n")

    print("Threshold Policy (order 50 if inv < 20):")
    s = run_policy(env, threshold_policy, n_episodes=20)
    print(f"  Profit: {s['mean_profit']:.1f} | Stockouts: {s['mean_stockouts']:.1f} | Fill Rate: {s['mean_fill_rate']:.3f}")
