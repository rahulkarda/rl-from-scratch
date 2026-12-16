import numpy as np

try:
    from utils import clip_array_values, compute_l2_norm
except ImportError:
    from src.utils import clip_array_values, compute_l2_norm


def test_clip_array_values():
    vals = [1, 2, 10]
    clipped = clip_array_values(vals, min_value=0, max_value=5)
    assert np.allclose(clipped, [1, 2, 5])

    vals2 = [-5.0, 0.0, 5.0]
    clipped2 = clip_array_values(vals2, min_value=-2.0, max_value=2.0)
    assert np.allclose(clipped2, [-2.0, 0.0, 2.0])


def test_compute_l2_norm():
    vec = [1, 2, 2]
    norm = compute_l2_norm(vec)
    assert np.isclose(norm, 3.0)

    vec2 = [0.0, 4.0, -3.0]
    norm2 = compute_l2_norm(vec2)
    assert np.isclose(norm2, 5.0)


def run():
    test_clip_array_values()
    test_compute_l2_norm()
    print("clip_array_values and compute_l2_norm tests passed.")


if __name__ == "__main__":
    run()
