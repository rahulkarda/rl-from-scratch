import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(__file__))

from utils import log_mean_exp


def test_log_mean_exp_basic():
    values = [1.0, 2.0, 3.0]
    res = log_mean_exp(values)
    expected = float(np.log(np.mean(np.exp(values))))
    assert np.isclose(res, expected)


def test_log_mean_exp_numerical_stability():
    large_values = [1000.0, 1001.0, 1002.0]
    res = log_mean_exp(large_values)
    expected = 1002.0 + np.log((np.exp(-2.0) + np.exp(-1.0) + 1.0) / 3.0)
    assert np.isclose(res, expected)
    assert not np.isnan(res) and not np.isinf(res)


def test_log_mean_exp_empty():
    assert log_mean_exp([]) == float("-inf")


def run():
    test_log_mean_exp_basic()
    test_log_mean_exp_numerical_stability()
    test_log_mean_exp_empty()
    print("log_mean_exp tests passed.")


if __name__ == "__main__":
    run()
