"""
Plotting utilities for reward curves and algorithm comparison.

Overview:
- plot_returns_dict: Plot smoothed episode returns from a dictionary of algorithm names to return lists.
- plot_reward_curves: Load and plot smoothed reward curves directly from experiment log directories.

Usage:
    from plot_utils import plot_reward_curves, plot_returns_dict
    plot_returns_dict({"DQN": returns_dqn, "A2C": returns_a2c}, window_size=10, save_path="comparison.png")
    plot_reward_curves({"DQN": "logs/dqn_cartpole", "A2C": "logs/a2c_cartpole"}, save_path="curves.png")
"""
import os
from typing import Dict, List, Optional, Tuple
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from utils import moving_average, moving_std
    from logger import Logger
except ImportError:
    from src.utils import moving_average, moving_std
    from src.logger import Logger


def _plot_single_curve(
    ax: plt.Axes,
    label: str,
    returns: List[float],
    window_size: int,
    show_std: bool,
    linewidth: float = 2.0,
    alpha_std: float = 0.15,
) -> None:
    """Helper to compute smoothed statistics and plot a single curve on axes."""
    if not returns:
        return
    arr = np.array(returns, dtype=float)
    effective_window = max(1, min(int(window_size), len(arr)))
    smoothed = moving_average(arr, window_size=effective_window)
    x = np.arange(1, len(arr) + 1)
    ax.plot(x, smoothed, label=label, linewidth=linewidth)

    if show_std and len(arr) >= effective_window:
        stds = moving_std(arr, window_size=effective_window)
        ax.fill_between(x, smoothed - stds, smoothed + stds, alpha=alpha_std)


def _setup_axes(ax: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    """Helper to configure grid, labels, title, and legend for a plot axes."""
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle="--", alpha=0.6)
    handles, _ = ax.get_legend_handles_labels()
    if handles:
        ax.legend(loc="best")


def _save_figure(fig: plt.Figure, save_path: str) -> None:
    """Helper to save figure to disk, ensuring directory exists."""
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    fig.savefig(save_path, dpi=300)


def plot_returns_dict(
    returns_dict: Dict[str, List[float]],
    window_size: int = 10,
    title: str = "Learning Curves",
    xlabel: str = "Episode",
    ylabel: str = "Return",
    save_path: Optional[str] = None,
    show_std: bool = False,
    figsize: Tuple[int, int] = (10, 5),
    linewidth: float = 2.0,
    alpha_std: float = 0.15,
) -> plt.Figure:
    """
    Plot smoothed reward curves from a dictionary mapping algorithm names to return lists.

    Args:
        returns_dict (dict): Map of algorithm label to list of episode returns.
        window_size (int): Moving average window size for curve smoothing.
        title (str): Title of the plot.
        xlabel (str): Label for X-axis.
        ylabel (str): Label for Y-axis.
        save_path (str, optional): If provided, saves figure to this path.
        show_std (bool): If True, plots rolling std ribbon around moving average.
        figsize (tuple): Figure dimensions (width, height) in inches.
        linewidth (float): Width of line for plotted curves.
        alpha_std (float): Opacity of standard deviation ribbon.

    Returns:
        plt.Figure: Matplotlib figure handle.
    """
    fig, ax = plt.subplots(figsize=figsize)
    for label, returns in returns_dict.items():
        _plot_single_curve(
            ax=ax,
            label=label,
            returns=returns,
            window_size=window_size,
            show_std=show_std,
            linewidth=linewidth,
            alpha_std=alpha_std,
        )

    _setup_axes(ax, title, xlabel, ylabel)
    fig.tight_layout()

    if save_path:
        _save_figure(fig, save_path)

    return fig


def plot_reward_curves(
    log_dirs: Dict[str, str],
    window_size: int = 10,
    title: str = "Learning Curves",
    save_path: Optional[str] = None,
    show_std: bool = False,
    figsize: Tuple[int, int] = (10, 5),
    linewidth: float = 2.0,
    alpha_std: float = 0.15,
) -> plt.Figure:
    """
    Load episode returns from logger directories and plot their learning curves.

    Args:
        log_dirs (dict): Mapping of algorithm label to log directory path.
        window_size (int): Window size for moving average smoothing.
        title (str): Title for the plot.
        save_path (str, optional): Path to save the output plot figure.
        show_std (bool): If True, shows rolling std ribbon.
        figsize (tuple): Figure dimensions (width, height) in inches.
        linewidth (float): Width of line for plotted curves.
        alpha_std (float): Opacity of standard deviation ribbon.

    Returns:
        plt.Figure: Matplotlib figure handle.
    """
    returns_dict = {}
    for label, log_dir in log_dirs.items():
        logger = Logger(log_dir=log_dir)
        returns = logger.read_episode_returns()
        returns_dict[label] = returns

    return plot_returns_dict(
        returns_dict,
        window_size=window_size,
        title=title,
        save_path=save_path,
        show_std=show_std,
        figsize=figsize,
        linewidth=linewidth,
        alpha_std=alpha_std,
    )
