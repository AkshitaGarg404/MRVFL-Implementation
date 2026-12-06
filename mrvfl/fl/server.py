"""Server side: aggregation and evaluation of the global model."""

import torch
import torch.nn as nn
from torch.nn.utils import vector_to_parameters


def aggregate(global_vec: torch.Tensor, deltas: list, weights: list) -> torch.Tensor:
    """Algorithm 1, line 18:   w_{r+1} = w_r + Σ_v q_v · Δ_v

    `deltas` should already be amplified (α_v·Δ_v) by the caller.
    `weights` are the raw data sizes |D_v|; they're normalised here so Σ q_v = 1,
    as Eq. (1) requires. If no vehicle delivered an update, the model is unchanged.
    """
    if not deltas:
        return global_vec.clone()
    w = torch.tensor(weights, dtype=global_vec.dtype, device=global_vec.device)
    q = w / w.sum()
    update = torch.stack(deltas).mul(q.unsqueeze(1)).sum(dim=0)
    return global_vec + update


@torch.no_grad()
def evaluate(model: nn.Module, global_vec: torch.Tensor,
             x: torch.Tensor, y: torch.Tensor, batch_size: int = 1000):
    """Return (accuracy, mean cross-entropy loss) of the global model on (x, y)."""
    # Copy so the model's parameters don't alias global_vec (see client.py).
    vector_to_parameters(global_vec.clone(), model.parameters())
    model.eval()
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    correct, total_loss = 0, 0.0
    for start in range(0, len(y), batch_size):
        xb, yb = x[start:start + batch_size], y[start:start + batch_size]
        out = model(xb)
        total_loss += loss_fn(out, yb).item()
        correct += (out.argmax(1) == yb).sum().item()
    return correct / len(y), total_loss / len(y)
