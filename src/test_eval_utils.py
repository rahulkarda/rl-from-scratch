import pytest
from src.eval_utils import (
    compute_time_to_threshold,
    compute_efficiency_stats,
    compare_efficiency,
)


def test_compute_time_to_threshold():
    returns = [10.0, 20.0, 30.0, 40.0, 50.0]
    idx = compute_time_to_threshold(returns, threshold=25.0, window_size=1)
    assert idx == 2

    assert compute_time_to_threshold([], threshold=10.0) is None
    assert compute_time_to_threshold([1.0, 2.0], threshold=100.0) is None


def test_compute_efficiency_stats():
    returns = [10.0, 20.0, 30.0]
    timestamps = [0.1, 0.5, 1.2]
    stats = compute_efficiency_stats(returns, timestamps=timestamps, threshold=20.0, window_size=1)
    assert stats["reached_threshold"] is True
    assert stats["episodes_to_threshold"] == 2
    assert stats["wall_clock_to_threshold"] == 0.5


def test_compare_efficiency():
    data = {
        "DQN": {"returns": [10.0, 20.0, 30.0, 40.0], "timestamps": [1.0, 2.0, 3.0, 4.0]},
        "PPO": {"returns": [25.0, 35.0, 45.0, 55.0], "timestamps": [0.5, 1.0, 1.5, 2.0]},
    }
    results = compare_efficiency(data, threshold=30.0, window_size=1, baseline_name="DQN")
    assert results["DQN"]["episodes_to_threshold"] == 3
    assert results["PPO"]["episodes_to_threshold"] == 2
    assert results["PPO"]["relative_sample_speedup"] == 1.5
    assert results["PPO"]["relative_time_speedup"] == 3.0 / 1.0
