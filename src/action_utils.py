"""
Action selection and scaling utilities for continuous action space RL.

Overview:
- rescale_action: Map continuous actions from network bounds [-1, 1] to environment bounds [low, high].
- unscale_action: Map continuous actions from environment bounds [low, high] back to [-1, 1].
- clip_action: Ensure action values stay strictly within valid environment bounds.
- add_gaussian_noise: Add zero-mean Gaussian noise to continuous actions with optional clipping.

Usage:
    from action_utils import rescale_action, unscale_action, clip_action, add_gaussian_noise
    action = rescale_action(tanh_output, low=-2.0, high=2.0)
    norm_action = unscale_action(action, low=-2.0, high=2.0)
    action = clip_action(action, low=-2.0, high=2.0)
    noisy_action = add_gaussian_noise(action, std=0.1, low=-2.0, high=2.0)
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
