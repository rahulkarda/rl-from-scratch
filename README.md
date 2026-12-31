# rl-from-scratch

Implementing classic reinforcement learning algorithms from the ground up. No stable-baselines, no high-level wrappers — just PyTorch and Gym.

## Goals

- Understand each algorithm by writing it from scratch (not copying or using wrappers)
- Match published reward curves on standard envs (CartPole, Pendulum, etc.)
- Keep each algorithm in a single readable file (no spaghetti, easy to follow)
- Document hyperparameter choices and what actually mattered (not just copy defaults)
- Provide clear utilities for replay, exploration, logging, and seeding

## Status

Just starting. See [ROADMAP.md](ROADMAP.md).

## Setup

```bash
pip install -r requirements.txt
```

## Usage examples

- **ReplayBuffer**:
  ```python
  from replay import ReplayBuffer, Transition
  buf = ReplayBuffer(capacity=10000)
  buf.push(Transition(state, action, reward, next_state, done))
  batch = buf.sample(batch_size=32)
  buf.save('buffer.pkl')
  buf.load('buffer.pkl')
  ```

- **PrioritizedReplayBuffer**:
  ```python
  from prioritized_replay import PrioritizedReplayBuffer, Transition
  buf = PrioritizedReplayBuffer(capacity=10000, alpha=0.6)
  buf.push(Transition(state, action, reward, next_state, done), priority=1.0)
  batch, indices, weights = buf.sample(batch_size=32, beta=0.4)
  buf.update_priorities(indices, new_priorities)
  buf.save('buffer_prio.pkl')
  buf.load('buffer_prio.pkl')
  ```

- **EpsilonGreedyExplorer**:
  ```python
  from explorer import EpsilonGreedyExplorer
  explorer = EpsilonGreedyExplorer(epsilon_start=1.0, epsilon_final=0.01, epsilon_decay=50000)
  action = explorer.select_action(q_values)
  explorer.step()
  explorer.save('explorer.json')
  explorer.load('explorer.json')
  ```

- **Logger**:
  ```python
  from logger import Logger
  logger = Logger(log_dir="logs/test")
  logger.log_scalar("loss", 0.123, step=10)
  logger.log_episode_return(42.0, episode=3)
  logger.log_scalars({"epsilon": 0.13, "reward": 17.5}, step=20)
  scalars = logger.read_scalars()
  returns = logger.read_episode_returns()
  ```

- **Action Utilities**:
  ```python
  from action_utils import rescale_action, unscale_action, add_gaussian_noise, OrnsteinUhlenbeckNoise
  scaled_action = rescale_action(tanh_output, low=-2.0, high=2.0)
  noisy_action = add_gaussian_noise(scaled_action, std=0.1, low=-2.0, high=2.0)
  ou_noise = OrnsteinUhlenbeckNoise(size=1, sigma=0.2)
  noise = ou_noise.sample()
  ```

- **Model Utilities**:
  ```python
  from model_utils import hard_update, soft_update, set_requires_grad, count_parameters, clip_grad_norm
  hard_update(target_net, source_net)
  soft_update(target_net, source_net, tau=0.005)
  set_requires_grad(target_net, requires_grad=False)
  trainable_params = count_parameters(net, trainable_only=True)
  grad_norm = clip_grad_norm(net, max_norm=1.0)
  ```

- **Plotting Utilities**:
  ```python
  from plot_utils import plot_returns_dict, plot_reward_curves
  plot_returns_dict({"DQN": returns_dqn, "A2C": returns_a2c}, window_size=10, save_path="comparison.png")
  plot_reward_curves({"DQN": "logs/dqn_cartpole", "A2C": "logs/a2c_cartpole"}, save_path="curves.png")
  ```

- **Evaluation Utilities**:
  ```python
  from eval_utils import compute_efficiency_stats, compare_efficiency
  stats = compute_efficiency_stats(returns, timestamps, threshold=195.0, window_size=10)
  comparison = compare_efficiency({"DQN": dqn_data, "PPO": ppo_data}, threshold=195.0, baseline_name="DQN")
  ```

- **Timing Utilities**:
  ```python
  from timing_utils import Timer, ThroughputTracker
  with Timer() as timer:
      # run training step
      pass
  print(f"Elapsed: {timer.elapsed:.3f}s")
  tracker = ThroughputTracker()
  tracker.update(steps=100)
  print(f"Throughput: {tracker.fps:.1f} steps/s")
  ```

- **General Utilities**:
  ```python
  from utils import moving_average, compute_gae_advantages, clip_array_values, log_mean_exp
  smoothed = moving_average(returns, window_size=10)
  advantages = compute_gae_advantages(rewards, values, next_values, dones, gamma=0.99, lam=0.95)
  clipped = clip_array_values(arr, min_value=0.0, max_value=1.0)
  lme = log_mean_exp([1.0, 2.0, 3.0])
  ```

- **Seeding**:
  ```python
  from utils import set_seed, seed_everything
  set_seed(42)
  # Or with Gym env:
  seed_everything(42, env=env)
  ```
