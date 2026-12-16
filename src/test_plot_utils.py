import os
import tempfile
try:
    from plot_utils import plot_returns_dict, plot_reward_curves
    from logger import Logger
except ImportError:
    from src.plot_utils import plot_returns_dict, plot_reward_curves
    from src.logger import Logger


def test_plot_returns_dict():
    returns_dict = {
        "DQN": [10.0, 12.0, 15.0, 20.0, 25.0, 30.0],
        "A2C": [5.0, 8.0, 14.0, 18.0, 22.0, 28.0],
    }
    with tempfile.TemporaryDirectory() as tmpdir:
        save_path = os.path.join(tmpdir, "test_plot.png")
        fig = plot_returns_dict(returns_dict, window_size=3, save_path=save_path, show_std=True)
        assert os.path.exists(save_path)
        assert fig is not None


def test_plot_reward_curves():
    with tempfile.TemporaryDirectory() as tmpdir:
        dir1 = os.path.join(tmpdir, "alg1")
        dir2 = os.path.join(tmpdir, "alg2")
        logger1 = Logger(log_dir=dir1)
        logger2 = Logger(log_dir=dir2)
        for ep, r in enumerate([10, 20, 30]):
            logger1.log_episode_return(r, episode=ep)
        for ep, r in enumerate([5, 15, 25]):
            logger2.log_episode_return(r, episode=ep)

        save_path = os.path.join(tmpdir, "curves.png")
        fig = plot_reward_curves({"Alg1": dir1, "Alg2": dir2}, window_size=2, save_path=save_path)
        assert os.path.exists(save_path)
        assert fig is not None


def run():
    test_plot_returns_dict()
    test_plot_reward_curves()
    print("Plot utils tests passed.")


if __name__ == "__main__":
    run()
