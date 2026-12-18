"""
Model parameter update utilities for target networks in RL algorithms.

Overview:
- hard_update: Directly copy weights from source network to target network.
- soft_update: Perform Polyak averaging to smoothly update target network parameters.
- set_requires_grad: Toggle gradients on or off for a module's parameters.
- count_parameters: Count total or trainable parameters in a PyTorch module.
- compute_grad_norm: Compute total gradient norm for parameters of a PyTorch module.
- clip_grad_norm: Clip gradient norm across all parameters of a PyTorch module.

Usage:
    from model_utils import hard_update, soft_update, set_requires_grad, count_parameters, compute_grad_norm, clip_grad_norm
    hard_update(target_critic, critic)
    soft_update(target_critic, critic, tau=0.005)
    set_requires_grad(critic, requires_grad=False)
    num_params = count_parameters(critic)
    grad_norm = compute_grad_norm(critic)
    total_norm = clip_grad_norm(critic, max_norm=1.0)
"""
import torch
import torch.nn as nn


def hard_update(target_net: nn.Module, source_net: nn.Module) -> None:
    """
    Copy parameter weights directly from source_net to target_net.

    Args:
        target_net (nn.Module): Target neural network.
        source_net (nn.Module): Source neural network.
    """
    target_net.load_state_dict(source_net.state_dict())


def soft_update(target_net: nn.Module, source_net: nn.Module, tau: float) -> None:
    """
    Perform soft Polyak update on target_net parameters:
    target_param = tau * source_param + (1 - tau) * target_param

    Args:
        target_net (nn.Module): Target neural network.
        source_net (nn.Module): Source neural network.
        tau (float): Polyak interpolation parameter in (0, 1].
    """
    with torch.no_grad():
        for target_param, param in zip(target_net.parameters(), source_net.parameters()):
            target_param.copy_(tau * param + (1.0 - tau) * target_param)


def set_requires_grad(net: nn.Module, requires_grad: bool = True) -> None:
    """
    Set requires_grad attribute for all parameters in a PyTorch module.

    Args:
        net (nn.Module): Neural network module.
        requires_grad (bool): Whether gradients should be calculated for parameters.
    """
    for param in net.parameters():
        param.requires_grad = requires_grad


def count_parameters(net: nn.Module, trainable_only: bool = True) -> int:
    """
    Count total or trainable parameters in a PyTorch module.

    Args:
        net (nn.Module): PyTorch module.
        trainable_only (bool): If True, count only parameters with requires_grad=True.

    Returns:
        int: Parameter count.
    """
    if trainable_only:
        return sum(p.numel() for p in net.parameters() if p.requires_grad)
    return sum(p.numel() for p in net.parameters())


def compute_grad_norm(net: nn.Module, norm_type: float = 2.0) -> float:
    """
    Compute gradient norm across all parameters of a PyTorch module.

    Args:
        net (nn.Module): PyTorch module.
        norm_type (float): Type of the used p-norm (default: 2.0 for L2 norm).

    Returns:
        float: Total norm of the gradients, or 0.0 if no gradients exist.
    """
    grads = [p.grad for p in net.parameters() if p.grad is not None]
    if not grads:
        return 0.0

    with torch.no_grad():
        if norm_type == float("inf"):
            return float(max(g.abs().max().item() for g in grads))
        norms = [torch.norm(g, norm_type) for g in grads]
        total_norm = torch.norm(torch.stack(norms), norm_type)
        return float(total_norm.item())


def clip_grad_norm(net: nn.Module, max_norm: float, norm_type: float = 2.0) -> float:
    """
    Clip total gradient norm across all parameters of a PyTorch module.

    Args:
        net (nn.Module): PyTorch module.
        max_norm (float): Maximum allowed gradient norm.
        norm_type (float): Type of the used p-norm (default: 2.0 for L2 norm).

    Returns:
        float: Total norm of the parameters before clipping, or 0.0 if no gradients exist.
    """
    params = [p for p in net.parameters() if p.grad is not None]
    if not params:
        return 0.0

    total_norm = torch.nn.utils.clip_grad_norm_(params, max_norm=max_norm, norm_type=norm_type)
    return float(total_norm.item())
