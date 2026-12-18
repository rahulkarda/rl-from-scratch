import torch
import torch.nn as nn
try:
    from model_utils import (
        hard_update,
        soft_update,
        set_requires_grad,
        count_parameters,
        compute_grad_norm,
        clip_grad_norm,
    )
except ImportError:
    from src.model_utils import (
        hard_update,
        soft_update,
        set_requires_grad,
        count_parameters,
        compute_grad_norm,
        clip_grad_norm,
    )


def test_hard_update():
    src = nn.Linear(2, 2)
    tgt = nn.Linear(2, 2)
    with torch.no_grad():
        src.weight.fill_(1.0)
        tgt.weight.fill_(0.0)
    hard_update(tgt, src)
    assert torch.allclose(tgt.weight, src.weight)


def test_soft_update():
    src = nn.Linear(2, 2)
    tgt = nn.Linear(2, 2)
    with torch.no_grad():
        src.weight.fill_(1.0)
        tgt.weight.fill_(0.0)
    soft_update(tgt, src, tau=0.5)
    assert torch.allclose(tgt.weight, torch.tensor([[0.5, 0.5], [0.5, 0.5]]))


def test_set_requires_grad():
    net = nn.Linear(2, 2)
    set_requires_grad(net, False)
    for p in net.parameters():
        assert not p.requires_grad
    set_requires_grad(net, True)
    for p in net.parameters():
        assert p.requires_grad


def test_count_parameters():
    net = nn.Linear(2, 2)
    assert count_parameters(net) == 6
    net.bias.requires_grad = False
    assert count_parameters(net, trainable_only=True) == 4
    assert count_parameters(net, trainable_only=False) == 6


def test_compute_grad_norm():
    net = nn.Linear(2, 1, bias=False)
    x = torch.ones(1, 2)
    out = net(x)
    out.backward()
    norm = compute_grad_norm(net)
    assert abs(norm - 1.4142135) < 1e-4


def test_clip_grad_norm():
    net = nn.Linear(2, 1, bias=False)
    x = torch.tensor([[3.0, 4.0]])
    out = net(x)
    out.backward()
    initial_norm = clip_grad_norm(net, max_norm=1.0)
    assert abs(initial_norm - 5.0) < 1e-4
    clipped_norm = compute_grad_norm(net)
    assert abs(clipped_norm - 1.0) < 1e-4


def run():
    test_hard_update()
    test_soft_update()
    test_set_requires_grad()
    test_count_parameters()
    test_compute_grad_norm()
    test_clip_grad_norm()
    print("Model utils tests passed.")


if __name__ == "__main__":
    run()
