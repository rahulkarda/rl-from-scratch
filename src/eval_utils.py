"""
Evaluation utilities for comparing RL algorithm efficiency (sample efficiency and wall-clock runtime).

Overview:
- compute_time_to_threshold: Find first episode index where smoothed return reaches a threshold.
- compute_efficiency_stats: Compute sample count and wall-clock time required to reach a target return.
"""
from typing import List, Dict, Any, Optional
import numpy as np

try:
    from utils import moving_average
except ImportError:
    from src.utils import moving_average


def compute_time_to_threshold(
    returns: List[float],
    threshold: float,
    window_size: int = 10,
) -> Optional[int]:
    """
    Find the first episode index where moving average return reaches or exceeds a threshold.

    Args:
        returns (list of float): Episode returns.
        threshold (float): Target performance threshold to reach.
        window_size (int): Moving average window size for smoothing.

    Returns:
        int or None: 0-based episode index when threshold was first reached, or None if not reached.
    """
    if not returns:
        return None
    arr = np.array(returns, dtype=float)
    window_size = max(1, int(window_size))
    if len(arr) < window_size:
        smoothed = arr
    else:
        smoothed = moving_average(arr, window_size=window_size)

    matches = np.where(smoothed >= threshold)[0]
    if len(matches) == 0:
        return None
    return int(matches[0])


def compute_efficiency_stats(
    returns: List[float],
    timestamps: Optional[List[float]] = None,
    threshold: float = 0.0,
    window_size: int = 10,
) -> Dict[str, Any]:
    """
    Compute sample and wall-clock time efficiency to reach a target return threshold.

    Args:
        returns (list of float): Sequence of episode returns.
        timestamps (list of float, optional): Elapsed wall-clock time (seconds) at each episode.
        threshold (float): Target return threshold.
        window_size (int): Window size for moving average return.

    Returns:
        dict: Summary containing 'episodes_to_threshold', 'wall_clock_to_threshold', and 'reached_threshold'.
    """
    ep_idx = compute_time_to_threshold(returns, threshold=threshold, window_size=window_size)
    if ep_idx is None:
        return {
            "episodes_to_threshold": None,
            "wall_clock_to_threshold": None,
            "reached_threshold": False,
        }

    wall_time = (
        float(timestamps[ep_idx])
        if timestamps is not None and ep_idx < len(timestamps)
        else None
    )
    return {
        "episodes_to_threshold": ep_idx + 1,
        "wall_clock_to_threshold": wall_time,
        "reached_threshold": True,
    }
