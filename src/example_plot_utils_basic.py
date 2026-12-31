"""
Basic usage example for plot utilities in plot_utils.py.
"""
import os
import tempfile
import matplotlib
matplotlib.use("Agg")

try:
    from plot_utils import plot_returns_dict
except ImportError:
    from src.plot_utils import plot_returns_dict


def main():
    # Synthetic episode return data for two algorithms
    dqn_returns = [10.0 + i * 1.5 for i in range(20)]
    ppo_returns = [12.0 + i * 2.0 for i in range(20)]

    returns_dict = {
        "DQN": dqn_returns,
        "PPO": ppo_returns,
    }

    with tempfile.TemporaryDirectory() as tmp_dir:
        save_path = os.path.join(tmp_dir, "learning_curves.png")
        fig = plot_returns_dict(
            returns_dict,
            window_size=5,
            title="CartPole-v1 Benchmark",
            save_path=save_path,
            show_std=True,
        )

        if os.path.exists(save_path):
            print(f"Successfully generated and saved plot to {save_path}")
        else:
            print("Failed to save plot figure.")


if __name__ == "__main__":
    main()
