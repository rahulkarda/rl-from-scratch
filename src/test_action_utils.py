import numpy as np
from action_utils import rescale_action, unscale_action, clip_action


def test_rescale_action_scalar():
    assert rescale_action(0.0, -2.0, 2.0) == 0.0
    assert rescale_action(-1.0, -2.0, 2.0) == -2.0
    assert rescale_action(1.0, -2.0, 2.0) == 2.0


def test_unscale_action_scalar():
    assert unscale_action(0.0, -2.0, 2.0) == 0.0
    assert unscale_action(-2.0, -2.0, 2.0) == -1.0
    assert unscale_action(2.0, -2.0, 2.0) == 1.0


def test_rescale_action_array():
    actions = np.array([-1.0, 0.0, 1.0])
    rescaled = rescale_action(actions, low=-5.0, high=5.0)
    np.testing.assert_allclose(rescaled, [-5.0, 0.0, 5.0])
    unscaled = unscale_action(rescaled, low=-5.0, high=5.0)
    np.testing.assert_allclose(unscaled, actions)


def test_clip_action():
    assert clip_action(3.0, -2.0, 2.0) == 2.0
    assert clip_action(-3.0, -2.0, 2.0) == -2.0
    actions = np.array([-3.0, 0.0, 3.0])
    clipped = clip_action(actions, low=-2.0, high=2.0)
    np.testing.assert_allclose(clipped, [-2.0, 0.0, 2.0])


def run():
    test_rescale_action_scalar()
    test_unscale_action_scalar()
    test_rescale_action_array()
    test_clip_action()
    print("Action utils tests passed.")


if __name__ == "__main__":
    run()
