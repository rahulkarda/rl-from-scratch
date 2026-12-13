"""
Model parameter update utilities for target networks in RL algorithms.

Overview:
- hard_update: Directly copy weights from source network to target network.
- soft_update: Perform Polyak averaging to smoothly update target network parameters.

Usage:
    from model_utils import hard_update, soft_update
    hard_update(target_critic, critic)
    soft_update(target_critic, critic, tau=0.005)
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
            target_param.data.copy_(tau * param.data + (1.0 - tau) * target_param.data)
