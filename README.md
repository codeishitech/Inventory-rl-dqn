# Inventory Optimization using Deep Reinforcement Learning

A DQN agent that learns optimal inventory replenishment policies by interacting
with a simulated single-product retail environment over 365-day episodes.

## Problem

Ordering too little causes stockouts (lost sales). Ordering too much inflates
holding costs. This project trains a DRL agent to balance both by learning from
simulation rather than using hand-crafted rules.

## Project Structure

```
inventory_rl/
    env/
        inventory_env.py      custom Gymnasium environment
    agent/
        train.py              DQN training with stable-baselines3
    baselines/
        baselines.py          fixed order and threshold policies
    evaluation/
        evaluate.py           runs all policies and prints comparison table
    plots/
        plot.py               generates all visualizations
    main.py                   runs everything end-to-end
    requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
```

Python 3.9+ recommended.

## Running

To train, evaluate, and plot everything in one shot:

```bash
python main.py
```

Or run individual steps:

```bash
# just train
python agent/train.py

# evaluate and compare all policies
python evaluation/evaluate.py

# generate plots (after evaluate.py has been run)
python plots/plot.py
```

## Environment

| Component     | Details                              |
|---------------|--------------------------------------|
| State         | Current inventory level (normalized) |
| Actions       | Order 0, 10, 20, ..., 100 units      |
| Demand        | Poisson(lambda=20) per day           |
| Episode       | 365 timesteps                        |
| Selling price | INR 50 per unit                      |
| Purchase cost | INR 20 per unit                      |
| Holding cost  | INR 2 per remaining unit             |
| Stockout      | INR 10 penalty per unmet unit        |

## Reward Function

```
Reward = (units_sold * 50) - (units_ordered * 20) - (remaining_inv * 2) - (unmet_demand * 10)
```

## Baselines

- Fixed Order Policy: orders 30 units every single day
- Threshold Policy: orders 50 units when inventory falls below 20, else orders nothing

## Evaluation Metrics

- Total profit over the episode
- Number of stockout days
- Average inventory level
- Fill rate (demand fulfilled / total demand)

## Plots Generated

- `plots/inventory_levels.png` - inventory vs demand over 365 days
- `plots/daily_profit.png` - daily reward with rolling average
- `plots/training_curve.png` - episode rewards during training
- `plots/policy_comparison.png` - bar chart comparing all three policies
- `plots/action_distribution.png` - which order quantities DQN prefers

## Future Work

- Add supplier lead time (order arrives after N days)
- Seasonal demand patterns
- Multi-product inventory with shared storage budget
- PPO for comparison against DQN
- Demand forecasting as an additional state feature
