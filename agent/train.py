import os
import sys
import numpy as np
from collections import deque

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from env.inventory_env import InventoryEnv


class NumpyDQN:
    """
    feedforward network: input(2) -> 128 -> 128 -> output(11)
    bigger hidden layer than before since we now have a 2-dim state.
    """

    def __init__(self, state_dim=2, action_dim=11, hidden=128, lr=5e-4):
        self.lr = lr
        self.action_dim = action_dim

        self.W1 = np.random.randn(state_dim, hidden) * np.sqrt(2.0 / state_dim)
        self.b1 = np.zeros(hidden)
        self.W2 = np.random.randn(hidden, hidden) * np.sqrt(2.0 / hidden)
        self.b2 = np.zeros(hidden)
        self.W3 = np.random.randn(hidden, action_dim) * np.sqrt(2.0 / hidden)
        self.b3 = np.zeros(action_dim)

    def relu(self, x):
        return np.maximum(0, x)

    def relu_grad(self, x):
        return (x > 0).astype(float)

    def forward(self, x):
        self.x0 = x
        self.z1 = x @ self.W1 + self.b1
        self.a1 = self.relu(self.z1)
        self.z2 = self.a1 @ self.W2 + self.b2
        self.a2 = self.relu(self.z2)
        self.z3 = self.a2 @ self.W3 + self.b3
        return self.z3

    def predict(self, x):
        x = np.atleast_2d(x)
        return self.forward(x)

    def train_step(self, states, targets):
        q_vals = self.forward(states)
        loss = np.mean((q_vals - targets) ** 2)
        dL = 2 * (q_vals - targets) / states.shape[0]

        dW3 = self.a2.T @ dL
        db3 = dL.sum(axis=0)
        da2 = dL @ self.W3.T

        dz2 = da2 * self.relu_grad(self.z2)
        dW2 = self.a1.T @ dz2
        db2 = dz2.sum(axis=0)
        da1 = dz2 @ self.W2.T

        dz1 = da1 * self.relu_grad(self.z1)
        dW1 = self.x0.T @ dz1
        db1 = dz1.sum(axis=0)

        # clip gradients to prevent exploding updates
        for grad in [dW1, dW2, dW3, db1, db2, db3]:
            np.clip(grad, -1.0, 1.0, out=grad)

        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        self.W3 -= self.lr * dW3
        self.b3 -= self.lr * db3

        return loss

    def get_weights(self):
        return (
            self.W1.copy(), self.b1.copy(),
            self.W2.copy(), self.b2.copy(),
            self.W3.copy(), self.b3.copy(),
        )

    def set_weights(self, weights):
        self.W1, self.b1, self.W2, self.b2, self.W3, self.b3 = [
            w.copy() for w in weights
        ]

    def save(self, path):
        np.savez(
            path,
            W1=self.W1, b1=self.b1,
            W2=self.W2, b2=self.b2,
            W3=self.W3, b3=self.b3,
        )

    @classmethod
    def load(cls, path):
        data = np.load(path + ".npz")
        net = cls()
        net.W1, net.b1 = data["W1"], data["b1"]
        net.W2, net.b2 = data["W2"], data["b2"]
        net.W3, net.b3 = data["W3"], data["b3"]
        return net


class ReplayBuffer:
    def __init__(self, capacity=100_000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        idx = np.random.choice(len(self.buffer), batch_size, replace=False)
        batch = [self.buffer[i] for i in idx]
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.int32),
            np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)


def train_dqn(total_timesteps=300_000, save_path="agent/dqn_inventory"):
    np.random.seed(42)
    env = InventoryEnv()

    online_net = NumpyDQN()
    target_net = NumpyDQN()
    target_net.set_weights(online_net.get_weights())

    buffer = ReplayBuffer(capacity=100_000)

    gamma = 0.99
    batch_size = 128
    learning_starts = 2000
    target_update_freq = 500
    eps_start = 1.0
    eps_end = 0.05
    eps_decay_steps = int(total_timesteps * 0.4)

    episode_rewards = []
    ep_raw_reward = 0.0
    obs, _ = env.reset()
    step = 0

    print("Starting DQN training...")

    while step < total_timesteps:
        eps = max(eps_end, eps_start - (eps_start - eps_end) * step / eps_decay_steps)

        if np.random.rand() < eps:
            action = np.random.randint(0, 11)
        else:
            q_vals = online_net.predict(obs)
            action = int(np.argmax(q_vals[0]))

        next_obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        buffer.push(obs.copy(), action, reward, next_obs.copy(), float(done))

        # track raw (unnormalized) reward for printing so numbers are readable
        ep_raw_reward += info["raw_reward"]
        obs = next_obs
        step += 1

        if done:
            episode_rewards.append(ep_raw_reward)
            ep_raw_reward = 0.0
            obs, _ = env.reset()

            if len(episode_rewards) % 50 == 0:
                recent = np.mean(episode_rewards[-50:])
                print(f"  Episode {len(episode_rewards):>4d} | Step {step:>7d} | Avg Reward (last 50): {recent:.1f} | Eps: {eps:.3f}")

        if len(buffer) >= learning_starts and step % 4 == 0:
            states, actions, rewards, next_states, dones = buffer.sample(batch_size)

            next_q = target_net.predict(next_states)
            max_next_q = next_q.max(axis=1)
            td_targets = rewards + gamma * max_next_q * (1 - dones)

            current_q = online_net.predict(states)
            for i, a in enumerate(actions):
                current_q[i, a] = td_targets[i]

            online_net.train_step(states, current_q)

        if step % target_update_freq == 0:
            target_net.set_weights(online_net.get_weights())

    print("Training done.")
    online_net.save(save_path)
    print(f"Model saved to {save_path}.npz")

    return online_net, episode_rewards


if __name__ == "__main__":
    model, rewards = train_dqn()
    np.save("agent/training_rewards.npy", np.array(rewards))
    print(f"Saved {len(rewards)} episode rewards.")
