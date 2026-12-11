"""
Action selection and scaling utilities for continuous action space RL.

Overview:
- rescale_action: Map continuous actions from network bounds [-1, 1] to environment bounds [low, high].
- unscale_action: Map continuous actions from environment bounds [low, high] back to [-1, 1].
- clip_action: Ensure action values stay strictly within valid environment bounds.
- add_gaussian_noise: Add zero-mean Gaussian noise to continuous actions with optional clipping.
- add_uniform_noise: Add uniform noise in [-noise_scale, noise_scale] to continuous actions.
- OrnsteinUhlenbeckNoise: Generate temporally correlated noise for continuous actions (e.g., DDPG).

Usage:
    from action_utils import rescale_action, unscale_action, clip_action, add_gaussian_noise, add_uniform_noise, OrnsteinUhlenbeckNoise
    action = rescale_action(tanh_output, low=-2.0, high=2.0)
    norm_action = unscale_action(action, low=-2.0, high=2.0)
    action = clip_action(action, low=-2.0, high=2.0)
    noisy_action = add_gaussian_noise(action, std=0.1, low=-2.0, high=2.0)
    uniform_noisy = add_uniform_noise(action, noise_scale=0.1, low=-2.0, high=2.0)
    ou_noise = OrnsteinUhlenbeckNoise(size=1, sigma=0.2)
    noise = ou_noise.sample()
"""
import numpy as np


def rescale_action(action, low, high):
    """
    Rescale an action from [-1, 1] range to target [low, high] environment bounds.

    Args:
        action (float, list, or np.ndarray): Action value(s) in [-1, 1].
        low (float, list, or np.ndarray): Lower bound of target range.
        high (float, list, or np.ndarray): Upper bound of target range.

    Returns:
        np.ndarray or float: Rescaled action in [low, high].
    """
    action = np.array(action, dtype=float)
    low = np.array(low, dtype=float)
    high = np.array(high, dtype=float)
    scaled = low + (action + 1.0) * 0.5 * (high - low)
    return float(scaled) if scaled.ndim == 0 else scaled


def unscale_action(action, low, high):
    """
    Unscale an action from environment bounds [low, high] back to [-1, 1] range.

    Args:
        action (float, list, or np.ndarray): Action value(s) in [low, high].
        low (float, list, or np.ndarray): Lower bound of target range.
        high (float, list, or np.ndarray): Upper bound of target range.

    Returns:
        np.ndarray or float: Unscaled action in [-1, 1].
    """
    action = np.array(action, dtype=float)
    low = np.array(low, dtype=float)
    high = np.array(high, dtype=float)
    unscaled = 2.0 * (action - low) / (high - low) - 1.0
    return float(unscaled) if unscaled.ndim == 0 else unscaled


def clip_action(action, low, high):
    """
    Clip continuous action values to ensure they lie strictly within [low, high].

    Args:
        action (float, list, or np.ndarray): Input action.
        low (float, list, or np.ndarray): Lower bound.
        high (float, list, or np.ndarray): Upper bound.

    Returns:
        np.ndarray or float: Clipped action.
    """
    action = np.array(action, dtype=float)
    low = np.array(low, dtype=float)
    high = np.array(high, dtype=float)
    clipped = np.clip(action, low, high)
    return float(clipped) if clipped.ndim == 0 else clipped


def add_gaussian_noise(action, std, low=None, high=None):
    """
    Add zero-mean Gaussian noise to continuous action and optionally clip to bounds.

    Args:
        action (float, list, or np.ndarray): Base action.
        std (float or np.ndarray): Standard deviation of Gaussian noise.
        low (float, list, or np.ndarray, optional): Lower bound for clipping.
        high (float, list, or np.ndarray, optional): Upper bound for clipping.

    Returns:
        np.ndarray or float: Noisy action.
    """
    action = np.array(action, dtype=float)
    noise = np.random.normal(0.0, std, size=action.shape)
    noisy_action = action + noise
    if low is not None and high is not None:
        noisy_action = np.clip(noisy_action, low, high)
    return float(noisy_action) if noisy_action.ndim == 0 else noisy_action


def add_uniform_noise(action, noise_scale, low=None, high=None):
    """
    Add uniform noise in [-noise_scale, noise_scale] to continuous action and optionally clip to bounds.

    Args:
        action (float, list, or np.ndarray): Base action.
        noise_scale (float or np.ndarray): Half-width of uniform noise interval.
        low (float, list, or np.ndarray, optional): Lower bound for clipping.
        high (float, list, or np.ndarray, optional): Upper bound for clipping.

    Returns:
        np.ndarray or float: Noisy action.
    """
    action = np.array(action, dtype=float)
    noise = np.random.uniform(-noise_scale, noise_scale, size=action.shape)
    noisy_action = action + noise
    if low is not None and high is not None:
        noisy_action = np.clip(noisy_action, low, high)
    return float(noisy_action) if noisy_action.ndim == 0 else noisy_action


class OrnsteinUhlenbeckNoise:
    """
    Ornstein-Uhlenbeck process for generating temporally correlated noise.

    Useful for continuous control exploration (e.g. DDPG) where
    time-correlated exploration is preferred over uncorrelated Gaussian noise.

    Args:
        size (int or tuple): Shape or dimension of the noise process.
        mu (float): Mean drift term (default: 0.0).
        theta (float): Rate of mean reversion (default: 0.15).
        sigma (float): Volatility/scale parameter (default: 0.2).
        dt (float): Time step increment (default: 1e-2).
    """

    def __init__(self, size, mu=0.0, theta=0.15, sigma=0.2, dt=1e-2):
        self.size = size if isinstance(size, tuple) else (size,)
        self.mu = mu
        self.theta = theta
        self.sigma = sigma
        self.dt = dt
        self.state = np.zeros(self.size, dtype=float)
        self.reset()

    def reset(self):
        """Reset noise state back to initial mean value."""
        self.state = np.full(self.size, self.mu, dtype=float)

    def sample(self):
        """
        Update state according to OU process dynamics and return sample.

        Returns:
            np.ndarray: Sampled noise array.
        """
        x = self.state
        dx = self.theta * (self.mu - x) * self.dt + self.sigma * np.sqrt(self.dt) * np.random.normal(size=self.size)
        self.state = x + dx
        return self.state.copy()
