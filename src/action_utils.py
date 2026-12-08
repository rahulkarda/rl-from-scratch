"""
Action selection and scaling utilities for continuous action space RL.

Overview:
- rescale_action: Map continuous actions from network bounds [-1, 1] to environment bounds [low, high].
- clip_action: Ensure action values stay strictly within valid environment bounds.

Usage:
    from action_utils import rescale_action, clip_action
    action = rescale_action(tanh_output, low=-2.0, high=2.0)
    action = clip_action(action, low=-2.0, high=2.0)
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
