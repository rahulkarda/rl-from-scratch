"""
Timing utilities for measuring wall-clock performance and training throughput.

Overview:
- Timer: Context manager to measure wall-clock time of code blocks.
- compute_throughput: Calculate steps per second given count and duration.
- format_seconds: Format execution time into a human-readable duration string.

Usage:
    from timing_utils import Timer, compute_throughput, format_seconds
    with Timer() as timer:
        # run training steps
        pass
    sps = compute_throughput(1000, timer.elapsed)
    time_str = format_seconds(timer.elapsed)
"""
import time
from typing import Optional


class Timer:
    """
    Context manager to measure wall-clock execution time in seconds.

    Usage:
        with Timer() as timer:
            # Code block to time
            pass
        print(f"Elapsed time: {timer.elapsed:.3f} s")
    """

    def __init__(self) -> None:
        self.start_time: Optional[float] = None
        self.elapsed: float = 0.0

    def __enter__(self) -> "Timer":
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self.start_time is not None:
            self.elapsed = time.perf_counter() - self.start_time


def compute_throughput(num_steps: int, duration_sec: float) -> float:
    """
    Compute throughput in steps (or samples) per second.

    Args:
        num_steps (int): Total number of steps or samples processed.
        duration_sec (float): Total wall-clock duration in seconds.

    Returns:
        float: Steps per second (0.0 if duration_sec <= 0).
    """
    if duration_sec <= 0 or num_steps < 0:
        return 0.0
    return float(num_steps / duration_sec)


def format_seconds(seconds: float) -> str:
    """
    Format time duration in seconds into a readable string.

    Args:
        seconds (float): Duration in seconds.

    Returns:
        str: Formatted time string (e.g. '12.34s', '1m 05s', '1h 02m 03s').
    """
    if seconds < 0:
        seconds = 0.0

    if seconds < 60:
        return f"{seconds:.2f}s"

    mins, secs = divmod(int(seconds), 60)
    hours, mins = divmod(mins, 60)

    if hours > 0:
        return f"{hours}h {mins:02d}m {secs:02d}s"
    return f"{mins}m {secs:02d}s"
