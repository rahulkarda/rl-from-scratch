"""
Evaluation utilities for comparing RL algorithm efficiency (sample efficiency and wall-clock runtime).

Overview:
- compute_time_to_threshold: Find first episode index where smoothed return reaches a threshold.
- compute_efficiency_stats: Compute sample count and wall-clock time required to reach a target return.
- compare_efficiency: Compare efficiency metrics across multiple algorithms with optional baseline speedups.

Usage:
    from eval_utils import compute_time_to_threshold, compute_efficiency_stats, compare_efficiency

    # Find episode index where moving average reaches threshold
    ep_idx = compute_time_to_threshold(returns, threshold=195.0, window_size=10)

    # Compute detailed efficiency stats for single run
    stats = compute_efficiency_stats(returns, timestamps, threshold=195.0)

    # Compare multiple algorithms against a baseline
    comparison = compare_efficiency(
        {"DQN": dqn_data, "PPO": ppo_data},
        threshold=195.0,
        baseline_name="DQN"
    )
"""
from typing import Any, Dict, List, Optional
import numpy as np

try:
    from utils import moving_average
except ImportError:
    from src.utils import moving_average


def _calculate_speedup(
    baseline_val: Optional[float],
    current_val: Optional[float],
) -> Optional[float]:
    """
    Helper to compute relative speedup ratio against a baseline value.

    Args:
        baseline_val (float, optional): Baseline metric value (episodes or wall-clock time).
        current_val (float, optional): Target metric value to compare against baseline.

    Returns:
        float or None: Speedup factor (baseline_val / current_val) if both values are valid, else None.
    """
    if baseline_val is None or baseline_val <= 0 or current_val is None or current_val <= 0:
        return None
    return float(baseline_val / current_val)


def _extract_wall_clock_time(
    timestamps: Optional[List[float]],
    episode_index: int,
) -> Optional[float]:
    """
    Helper to safely extract wall-clock timestamp at a given episode index.

    Args:
        timestamps (list of float, optional): Timestamp sequence recording elapsed time per episode.
        episode_index (int): Index of episode reached.

    Returns:
        float or None: Wall-clock time in seconds if timestamp exists at index, else None.
    """
    if timestamps is None or not (0 <= episode_index < len(timestamps)):
        return None
    ts = timestamps[episode_index]
    return float(ts) if ts is not None else None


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
    effective_window = max(1, min(int(window_size), len(returns_arr)))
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

    wall_clock_time = _extract_wall_clock_time(timestamps, episode_index)

    return {
        "episodes_to_threshold": episode_index + 1,
        "wall_clock_to_threshold": wall_clock_time,
        "reached_threshold": True,
    }


def _apply_baseline_speedups(
    results: Dict[str, Dict[str, Any]],
    baseline_name: str,
) -> None:
    """
    Helper to append relative speedups compared to a baseline algorithm.

    Modifies results dict in-place by adding 'relative_sample_speedup' and 'relative_time_speedup'.

    Args:
        results (dict): Dictionary mapping algorithm names to efficiency stats dicts.
        baseline_name (str): Name of baseline algorithm present in results.
    """
    base_stats = results.get(baseline_name)
    if not base_stats:
        return

    base_episodes = base_stats.get("episodes_to_threshold")
    base_time = base_stats.get("wall_clock_to_threshold")

    for stats in results.values():
        stats["relative_sample_speedup"] = _calculate_speedup(
            base_episodes, stats.get("episodes_to_threshold")
        )
        stats["relative_time_speedup"] = _calculate_speedup(
            base_time, stats.get("wall_clock_to_threshold")
        )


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
        dict: Mapping of algorithm name to efficiency stats, including relative speedups if baseline specified.
    """
    results = {}
    for name, alg_data in data.items():
        returns = alg_data.get("returns", [])
        timestamps = alg_data.get("timestamps", None)
        results[name] = compute_efficiency_stats(
            returns, timestamps=timestamps, threshold=threshold, window_size=window_size
        )

    if baseline_name:
        _apply_baseline_speedups(results, baseline_name)

    return results
