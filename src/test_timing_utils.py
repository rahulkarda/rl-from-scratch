import time
try:
    from timing_utils import Timer, compute_throughput, format_seconds
except ImportError:
    from src.timing_utils import Timer, compute_throughput, format_seconds


def test_timer():
    with Timer() as timer:
        time.sleep(0.01)
    assert timer.elapsed > 0.0


def test_compute_throughput():
    assert compute_throughput(100, 2.0) == 50.0
    assert compute_throughput(100, 0.0) == 0.0
    assert compute_throughput(-10, 2.0) == 0.0


def test_format_seconds():
    assert format_seconds(5.25) == "5.25s"
    assert format_seconds(65.0) == "1m 05s"
    assert format_seconds(3665.0) == "1h 01m 05s"


def run():
    test_timer()
    test_compute_throughput()
    test_format_seconds()
    print("Timing utils tests passed.")


if __name__ == "__main__":
    run()
