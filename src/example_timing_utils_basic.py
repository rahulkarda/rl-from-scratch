"""Basic usage example for timing utilities (Timer and ThroughputTracker)."""

import time

try:
    from timing_utils import Timer, ThroughputTracker
except ImportError:
    from src.timing_utils import Timer, ThroughputTracker


def main() -> None:
    print("=== Timer Example ===")
    with Timer() as timer:
        time.sleep(0.02)
    print(f"Elapsed: {timer.elapsed:.4f} seconds")

    print("\n=== ThroughputTracker Example ===")
    tracker = ThroughputTracker()
    for _ in range(3):
        time.sleep(0.01)
        tracker.update(steps=50)

    print(f"Total steps: {tracker.total_steps}")
    print(f"Current FPS: {tracker.fps:.1f}")


if __name__ == "__main__":
    main()
