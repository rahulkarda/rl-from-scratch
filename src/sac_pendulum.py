"""
Soft Actor-Critic (SAC) implementation on Pendulum-v1.

Overview:
- Off-policy actor-critic algorithm with maximum entropy framework.
- Uses continuous Gaussian policy with tanh squashing and log-prob correction.
- Twin Q-networks for critic to mitigate positive bias in Q-value estimation.
- Automatic entropy temperature (alpha) tuning based on target entropy.
- Integrated with ReplayBuffer, Logger, and Polyak (soft) target network updates.

Usage:
    from sac_pendulum import train_sac_pendulum
    train_sac_pendulum(seed=42, num_episodes=50)
"""
import gymnasium as gym
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np

try:
    from replay import ReplayBuffer, Transition
    from logger import Logger
    from utils import set_seed, soft_update
except ImportError:
    from src.replay import ReplayBuffer, Transition
    from src.logger import Logger
    from src.utils import set_seed, soft_update


class ValueNetwork(nn.Module):
    """Twin Q-network for SAC."""
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.q1 = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        self.q2 = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, state: torch.Tensor, action: torch.Tensor):
        x = torch.cat([state, action], dim=-1)
        return self.q1(x), self.q2(x)


class GaussianPolicy(nn.Module):
    """Gaussian policy with tanh squashing for continuous SAC."""
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256, max_action: float = 2.0):
        super().__init__()
        self.max_action = max_action
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.mean_linear = nn.Linear(hidden_dim, action_dim)
        self.log_std_linear = nn.Linear(hidden_dim, action_dim)

    def forward(self, state: torch.Tensor):
        x = self.net(state)
        mean = self.mean_linear(x)
        log_std = self.log_std_linear(x)
        log_std = torch.clamp(log_std, -20.0, 2.0)
        return mean, log_std

    def sample(self, state: torch.Tensor):
        mean, log_std = self.forward(state)
        std = log_std.exp()
        normal = torch.distributions.Normal(mean, std)
        x_t = normal.rsample()
        y_t = torch.tanh(x_t)
        action = y_t * self.max_action
        log_prob = normal.log_prob(x_t) - torch.log(1.0 - y_t.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        return action, log_prob


class SACAgent:
    """SAC agent with twin critics and automatic entropy adjustment."""
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        max_action: float = 2.0,
        lr: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        target_entropy: float = None,
    ):
        self.gamma = gamma
        self.tau = tau
        self.max_action = max_action

        self.actor = GaussianPolicy(state_dim, action_dim, max_action=max_action)
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr)

        self.critic = ValueNetwork(state_dim, action_dim)
        self.critic_target = ValueNetwork(state_dim, action_dim)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr)

        if target_entropy is None:
            self.target_entropy = -float(action_dim)
        else:
            self.target_entropy = target_entropy

        self.log_alpha = torch.zeros(1, requires_grad=True)
        self.alpha_optimizer = optim.Adam([self.log_alpha], lr=lr)

    @property
    def alpha(self):
        return self.log_alpha.exp()

    def select_action(self, state: np.ndarray, evaluate: bool = False) -> np.ndarray:
        state_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            if evaluate:
                mean, _ = self.actor(state_t)
                action = torch.tanh(mean) * self.max_action
            else:
                action, _ = self.actor.sample(state_t)
        return action.squeeze(0).numpy()

    def update(self, buffer: ReplayBuffer, batch_size: int = 256) -> dict:
        if len(buffer) < batch_size:
            return {}

        batch = buffer.sample(batch_size)
        states = torch.tensor(np.array([t.state for t in batch]), dtype=torch.float32)
        actions = torch.tensor(np.array([t.action for t in batch]), dtype=torch.float32)
        if actions.ndim == 1:
            actions = actions.unsqueeze(-1)
        rewards = torch.tensor(np.array([t.reward for t in batch]), dtype=torch.float32).unsqueeze(-1)
        next_states = torch.tensor(np.array([t.next_state for t in batch]), dtype=torch.float32)
        dones = torch.tensor(np.array([t.done for t in batch]), dtype=torch.float32).unsqueeze(-1)

        with torch.no_grad():
            next_actions, next_log_pi = self.actor.sample(next_states)
            q1_target, q2_target = self.critic_target(next_states, next_actions)
            min_q_target = torch.min(q1_target, q2_target) - self.alpha.detach() * next_log_pi
            target_q = rewards + (1.0 - dones) * self.gamma * min_q_target

        q1_pred, q2_pred = self.critic(states, actions)
        critic_loss = F.mse_loss(q1_pred, target_q) + F.mse_loss(q2_pred, target_q)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        pi, log_pi = self.actor.sample(states)
        q1_pi, q2_pi = self.critic(states, pi)
        min_q_pi = torch.min(q1_pi, q2_pi)
        actor_loss = (self.alpha.detach() * log_pi - min_q_pi).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        alpha_loss = -(self.log_alpha * (log_pi + self.target_entropy).detach()).mean()

        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()

        soft_update(self.critic_target, self.critic, self.tau)

        return {
            "critic_loss": critic_loss.item(),
            "actor_loss": actor_loss.item(),
            "alpha_loss": alpha_loss.item(),
            "alpha": self.alpha.item(),
        }


def train_sac_pendulum(
    seed: int = 42,
    num_episodes: int = 50,
    batch_size: int = 256,
    log_dir: str = "logs/sac_pendulum",
):
    """Train SAC on Pendulum-v1 and log statistics."""
    set_seed(seed)
    env = gym.make("Pendulum-v1")

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    max_action = float(env.action_space.high[0])

    agent = SACAgent(state_dim, action_dim, max_action=max_action)
    buffer = ReplayBuffer(capacity=100000)
    logger = Logger(log_dir=log_dir)

    episode_returns = []
    total_steps = 0

    for ep in range(num_episodes):
        state, _ = env.reset(seed=seed + ep)
        episode_return = 0.0
        done = False

        while not done:
            if len(buffer) < batch_size:
                action = env.action_space.sample()
            else:
                action = agent.select_action(state)

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            buffer.push(Transition(state, action, reward, next_state, done))
            state = next_state
            episode_return += reward
            total_steps += 1

            if len(buffer) >= batch_size:
                metrics = agent.update(buffer, batch_size=batch_size)
                if total_steps % 10 == 0 and metrics:
                    logger.log_scalars(metrics, step=total_steps)

        episode_returns.append(episode_return)
        logger.log_episode_return(episode_return, episode=ep)

        if (ep + 1) % 5 == 0:
            avg_return = np.mean(episode_returns[-5:])
            print(f"Episode {ep + 1}/{num_episodes} | Return: {episode_return:.2f} | Avg (5 ep): {avg_return:.2f}")

    env.close()
    return episode_returns


if __name__ == "__main__":
    train_sac_pendulum()
