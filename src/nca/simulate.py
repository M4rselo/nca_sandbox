from collections.abc import Sequence

import torch
from torch import nn


@torch.no_grad()
def record_rollout(
    model: nn.Module, x: torch.Tensor, steps: Sequence[int]
) -> torch.Tensor:
    """Wykonuje rollout modelu i zwraca stany z wybranych kroków.

    Args:
        model: model NCA wykonujący jeden krok automatu.
        x: stan początkowy o kształcie (B, C, H, W).
        steps: numery kroków, w których zapisywany jest stan
            (rosnąco, bez powtórzeń). 0 jako stan początkowy.

    Returns:
        Tensor o kształcie (len(steps), B, C, H, W) zawierający
        stany z kolejnych kroków.
    """

    num_steps = max(steps)
    record_at = set(steps)
    states = []

    if 0 in record_at:
        states.append(x.clone())

    for step in range(1, num_steps + 1):
        x = model(x)
        if step in record_at:
            states.append(x.clone())

    return torch.stack(states)


def circle_masks(n: int, height: int, width: int,
                 device: torch.device | str | None = None) -> torch.Tensor:
    """Losowe maski kół o kształcie (n, 1, H, W), z True wewnątrz koła.

    Współrzędne siatki są przeskalowane do [-1, 1]. Środki kół są losowane
    z [-0.5, 0.5], a promienie z [0.1, 0.4], jak w kodzie autorów.
    """
    y = torch.linspace(-1, 1, height, device=device).view(1, height, 1)
    x = torch.linspace(-1, 1, width, device=device).view(1, 1, width)
    center = torch.empty(2, n, 1, 1, device=device).uniform_(-0.5, 0.5)
    radius = torch.empty(n, 1, 1, device=device).uniform_(0.1, 0.4)

    inside = ((x - center[0]) / radius) ** 2 + ((y - center[1]) / radius) ** 2 < 1
    return inside.unsqueeze(1)


def damage_circles(states: torch.Tensor) -> torch.Tensor:
    """Zeruje w każdym stanie losowe koło, we wszystkich kanałach naraz.

    Args:
        states: stany o kształcie (B, C, H, W).

    Returns:
        Uszkodzone stany o tym samym kształcie.
    """
    n, _, height, width = states.shape
    return states * ~circle_masks(n, height, width, device=states.device)
