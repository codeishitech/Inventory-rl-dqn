import gymnasium as gym
import numpy as np
from gymnasium import spaces


class InventoryEnv(gym.Env):
    """
    Custom inventory management environment.
    Each episode = 365 days. Agent decides how many units to order each day.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self, max_inventory=200, avg_demand=20):
        super().__init__()

        self.max_inventory = max_inventory
        self.avg_demand = avg_demand
        self.episode_length = 365

        self.selling_price = 50
        self.purchase_cost = 20
        self.holding_cost = 2
        self.stockout_penalty = 10

        self.action_space = spaces.Discrete(11)

        # state: [normalized inventory, normalized day of year]
        # adding day helps the agent learn time-aware ordering patterns
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(2,), dtype=np.float32
        )

        self.current_inventory = 0
        self.day = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_inventory = 50
        self.day = 0
        return self._get_obs(), {}

    def _get_obs(self):
        inv_norm = self.current_inventory / self.max_inventory
        day_norm = self.day / self.episode_length
        return np.array([inv_norm, day_norm], dtype=np.float32)

    def step(self, action):
        units_ordered = action * 10

        self.current_inventory += units_ordered
        demand = np.random.poisson(self.avg_demand)
        units_sold = min(demand, self.current_inventory)
        unmet_demand = max(0, demand - self.current_inventory)

        self.current_inventory -= units_sold
        self.current_inventory = min(self.current_inventory, self.max_inventory)

        revenue = units_sold * self.selling_price
        procurement = units_ordered * self.purchase_cost
        holding = self.current_inventory * self.holding_cost
        penalty = unmet_demand * self.stockout_penalty

        raw_reward = revenue - procurement - holding - penalty

        # normalize reward so gradients stay well-scaled during training.
        # dividing by 1000 keeps values roughly in [-1, 1] range.
        reward = raw_reward / 1000.0

        self.day += 1
        terminated = self.day >= self.episode_length
        truncated = False

        info = {
            "demand": demand,
            "units_sold": units_sold,
            "unmet_demand": unmet_demand,
            "inventory": self.current_inventory,
            "revenue": revenue,
            "holding": holding,
            "penalty": penalty,
            "raw_reward": raw_reward,
        }

        return self._get_obs(), reward, terminated, truncated, info

    def render(self):
        print(f"Day {self.day} | Inventory: {self.current_inventory}")
