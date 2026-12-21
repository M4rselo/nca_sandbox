from collections.abc import Sequence

import torch
from torch import nn

@torch.no_grad()
def record_rollout(model: nn.Module, x: torch.Tensor, steps: Sequence[int]) -> torch.Tensor:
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
    
    for step in range(1, num_steps+1):
        x = model(x)
        if step in record_at:
            states.append(x.clone())
            
    return torch.stack(states)
