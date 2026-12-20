from eval_utils import compute_time_to_threshold, compute_efficiency_stats


def test_compute_time_to_threshold():
    returns = [10.0] * 5 + [100.0] * 10
    idx = compute_time_to_threshold(returns, threshold=80.0, window_size=5)
    assert idx is not None
    assert idx >= 5


def test_compute_time_to_threshold_unreached():
    returns = [10.0, 20.0, 30.0]
    assert compute_time_to_threshold(returns, threshold=100.0, window_size=1) is None


def test_compute_efficiency_stats():
    returns = [5.0, 10.0, 50.0, 100.0, 100.0]
    timestamps = [0.1, 0.5, 1.2, 2.0, 2.5]
    stats = compute_efficiency_stats(returns, timestamps, threshold=50.0, window_size=1)
    assert stats["reached_threshold"] is True
    assert stats["episodes_to_threshold"] == 3
    assert stats["wall_clock_to_threshold"] == 1.2
