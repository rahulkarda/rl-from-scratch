import torch
import torch.nn as nn
from model_utils import hard_update, soft_update, set_requires_grad, count_parameters


def test_hard_update():
    net1 = nn.Linear(4, 2)
    net2 = nn.Linear(4, 2)
    with torch.no_grad():
        for p in net1.parameters():
            p.fill_(1.0)
        for p in net2.parameters():
            p.fill_(0.0)

    hard_update(net2, net1)
    for p in net2.parameters():
        assert torch.allclose(p, torch.ones_like(p))


def test_soft_update():
    net1 = nn.Linear(4, 2)
    net2 = nn.Linear(4, 2)
    with torch.no_grad():
        for p in net1.parameters():
            p.fill_(1.0)
        for p in net2.parameters():
            p.fill_(0.0)

    soft_update(net2, net1, tau=0.1)
    for p in net2.parameters():
        assert torch.allclose(p, torch.full_like(p, 0.1))


def test_set_requires_grad():
    net = nn.Linear(4, 2)
    set_requires_grad(net, False)
    for p in net.parameters():
        assert not p.requires_grad

    set_requires_grad(net, True)
    for p in net.parameters():
        assert p.requires_grad


def test_count_parameters():
    net = nn.Linear(4, 2)
    assert count_parameters(net) == 10
    set_requires_grad(net, False)
    assert count_parameters(net, trainable_only=True) == 0
    assert count_parameters(net, trainable_only=False) == 10


if __name__ == "__main__":
    test_hard_update()
    test_soft_update()
    test_set_requires_grad()
    test_count_parameters()
    print("model_utils tests passed.")
