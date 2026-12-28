"""
Example demonstrating evaluation utilities for efficiency comparison.
"""
from eval_utils import compute_efficiency_stats, compare_efficiency


def main():
    dqn_returns = [10.0, 40.0, 100.0, 180.0, 198.0, 205.0]
    dqn_times = [0.5, 1.2, 2.5, 4.0, 5.1, 5.8]

    ppo_returns = [20.0, 80.0, 160.0, 200.0, 210.0, 215.0]
    ppo_times = [0.3, 0.8, 1.5, 2.2, 2.9, 3.5]

    stats = compute_efficiency_stats(
        dqn_returns, timestamps=dqn_times, threshold=195.0, window_size=3
    )
    print("DQN Efficiency Stats:")
    print(stats)

    data = {
        "DQN": {"returns": dqn_returns, "timestamps": dqn_times},
        "PPO": {"returns": ppo_returns, "timestamps": ppo_times},
    }
    comp = compare_efficiency(
        data, threshold=195.0, window_size=3, baseline_name="DQN"
    )
    print("\nAlgorithm Comparison:")
    for alg, metrics in comp.items():
        print(f"{alg}: {metrics}")


if __name__ == "__main__":
    main()
