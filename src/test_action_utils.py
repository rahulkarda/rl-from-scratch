import numpy as np
import pytest
from action_utils import (
    rescale_action,
    unscale_action,
    clip_action,
    add_gaussian_noise,
    add_uniform_noise,
    OrnsteinUhlenbeckNoise,
)


def test_rescale_action():
    assert rescale_action(0.0, low=-2.0, high=2.0) == 0.0
    assert rescale_action(-1.0, low=-2.0, high=2.0) == -2.0
    assert rescale_action(1.0, low=-2.0, high=2.0) == 2.0


def test_unscale_action():
    assert unscale_action(0.0, low=-2.0, high=2.0) == 0.0
    assert unscale_action(-2.0, low=-2.0, high=2.0) == -1.0
    assert unscale_action(2.0, low=-2.0, high=2.0) == 1.0


def test_clip_action():
    assert clip_action(3.0, low=-2.0, high=2.0) == 2.0
    assert clip_action(-3.0, low=-2.0, high=2.0) == -2.0
    assert clip_action(0.5, low=-2.0, high=2.0) == 0.5


def test_add_gaussian_noise():
    np.random.seed(42)
    action = 0.0
    noisy = add_gaussian_noise(action, std=0.1, low=-1.0, high=1.0)
    assert -1.0 <= noisy <= 1.0


def test_add_uniform_noise():
    np.random.seed(42)
    action = 0.0
    noisy = add_uniform_noise(action, noise_scale=0.2, low=-1.0, high=1.0)
    assert -0.2 <= noisy <= 0.2

    action_arr = np.array([0.5, -0.5])
    noisy_arr = add_uniform_noise(action_arr, noise_scale=0.1, low=-1.0, high=1.0)
    assert noisy_arr.shape == (2,)
    assert np.all(noisy_arr >= action_arr - 0.1)
    assert np.all(noisy_arr <= action_arr + 0.1)


def test_ornstein_uhlenbeck_noise():
    np.random.seed(42)
    ou = OrnsteinUhlenbeckNoise(size=2, mu=0.0, theta=0.15, sigma=0.2)
    sample1 = ou.sample()
    assert sample1.shape == (2,)
    sample2 = ou.sample()
    assert not np.array_equal(sample1, sample2)

    ou.reset()
    np.random.seed(42)
    sample1_again = ou.sample()
    np.testing.assert_allclose(sample1, sample1_again)
