"""
Evaluation utilities for comparing RL algorithm efficiency (sample efficiency and wall-clock runtime).

Overview:
- compute_time_to_threshold: Find first episode index where smoothed return reaches a threshold.
- compute_efficiency_stats: Compute sample count and wall-clock time required to reach a target return.
- compare_efficiency: Compare efficiency metrics across multiple algorithms with optional baseline speedups.
"""
from typing import Any, Dict, List, Optional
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

    returns_arr = np.array(returns, dtype=float)
    effective_window = max(1, int(window_size))

    if len(returns_arr) < effective_window:
        smoothed_returns = returns_arr
    else:
        smoothed_returns = moving_average(returns_arr, window_size=effective_window)

    matching_indices = np.where(smoothed_returns >= threshold)[0]
    if matching_indices.size == 0:
        return None

    return int(matching_indices[0])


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
    episode_index = compute_time_to_threshold(
        returns, threshold=threshold, window_size=window_size
    )

    if episode_index is None:
        return {
            "episodes_to_threshold": None,
            "wall_clock_to_threshold": None,
            "reached_threshold": False,
        }

    has_valid_timestamp = (
        timestamps is not None and 0 <= episode_index < len(timestamps)
    )
    wall_clock_time = (
        float(timestamps[episode_index]) if has_valid_timestamp else None
    )

    return {
        "episodes_to_threshold": episode_index + 1,
        "wall_clock_to_threshold": wall_clock_time,
        "reached_threshold": True,
    }


def compare_efficiency(
    data: Dict[str, Dict[str, Any]],
    threshold: float = 0.0,
    window_size: int = 10,
    baseline_name: Optional[str] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Compare sample and time efficiency metrics across multiple algorithms or runs.

    Args:
        data (dict): Dict mapping algorithm name to dict with keys 'returns' (List[float])
                     and optionally 'timestamps' (List[float]).
        threshold (float): Target performance threshold.
        window_size (int): Moving average window size.
        baseline_name (str, optional): Name of baseline algorithm to compute relative speedups against.

    Returns:
        dict: Mapping of algorithm name to efficiency stats, including relative speedup if baseline specified.
    """
    results = {}
    for name, alg_data in data.items():
        returns = alg_data.get("returns", [])
        timestamps = alg_data.get("timestamps", None)
        results[name] = compute_efficiency_stats(
            returns, timestamps=timestamps, threshold=threshold, window_size=window_size
        )

    if baseline_name and baseline_name in results:
        base_stats = results[baseline_name]
        base_episodes = base_stats.get("episodes_to_threshold")
        base_time = base_stats.get("wall_clock_to_threshold")

        for name, stats in results.items():
            sample_speedup = None
            time_speedup = None

            if (
                base_episodes is not None
                and stats["episodes_to_threshold"] is not None
                and stats["episodes_to_threshold"] > 0
            ):
                sample_speedup = float(base_episodes / stats["episodes_to_threshold"])

            if (
                base_time is not None
                and stats["wall_clock_to_threshold"] is not None
                and stats["wall_clock_to_threshold"] > 0
            ):
                time_speedup = float(base_time / stats["wall_clock_to_threshold"])

            stats["relative_sample_speedup"] = sample_speedup
            stats["relative_time_speedup"] = time_speedup

    return results
