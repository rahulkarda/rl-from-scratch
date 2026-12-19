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


def run_example():
    torch.manual_seed(42)

    # 1. Parameter counting and freezing
    net = nn.Sequential(
        nn.Linear(4, 8),
        nn.ReLU(),
        nn.Linear(8, 2),
    )
    target_net = nn.Sequential(
        nn.Linear(4, 8),
        nn.ReLU(),
        nn.Linear(8, 2),
    )

    total_params = count_parameters(net, trainable_only=False)
    print(f"Total parameters in network: {total_params}")

    set_requires_grad(target_net, requires_grad=False)
    target_trainable = count_parameters(target_net, trainable_only=True)
    print(f"Trainable parameters in target after freezing: {target_trainable}")

    # 2. Hard update: copy weights exactly
    hard_update(target_net, net)
    source_weight_sample = net[0].weight.data[0, :3].clone()
    target_weight_sample = target_net[0].weight.data[0, :3].clone()
    print("Weights match after hard update:", torch.allclose(source_weight_sample, target_weight_sample))

    # 3. Soft update (Polyak averaging)
    with torch.no_grad():
        net[0].weight.add_(1.0)
    soft_update(target_net, net, tau=0.1)
    print("Target weight updated smoothly towards source")

    # 4. Gradient norm calculation and clipping
    inputs = torch.randn(2, 4)
    out = net(inputs)
    loss = out.sum()
    loss.backward()

    norm_before = compute_grad_norm(net)
    print(f"Gradient norm before clipping: {norm_before:.4f}")

    clipped_norm = clip_grad_norm(net, max_norm=0.5)
    norm_after = compute_grad_norm(net)
    print(f"Gradient norm after clipping: {norm_after:.4f} (max_norm=0.5)")


if __name__ == "__main__":
    run_example()
