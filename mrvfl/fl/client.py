"""Local training on one vehicle.

Models are handled as flat parameter vectors (torch.nn.utils.parameters_to_vector)
so that the update  Δ = y_E − w  and the amplification  α·Δ  are one-liners.
"""

import torch
import torch.nn as nn
from torch.nn.utils import parameters_to_vector, vector_to_parameters


def local_train(model: nn.Module, global_vec: torch.Tensor,
                x: torch.Tensor, y: torch.Tensor,
                epochs: int, lr: float, batch_size: int,
                generator: torch.Generator) -> torch.Tensor:
    """Run `epochs` passes of plain SGD on (x, y), starting from global_vec.

    Implements lines 4, 7-10 of Algorithm 1:
        y_v ← w_r ;  repeat E_v times: y_v ← y_v − η·g_v ;  Δ_v = y_v − w_r

    Args:
        model:      a model instance used as scratch space (its weights are overwritten).
        global_vec: flat vector of the current global model w_r.
        x, y:       this vehicle's local data, already on the training device.
        epochs:     number of local epochs E_v actually performed (may be < E).
        generator:  CPU torch.Generator, so batch shuffling is reproducible.

    Returns:
        Δ_v, the flat model update (local model minus global model).
    """
    # .clone() matters: vector_to_parameters makes the parameters *views* into
    # the vector it's given, so without a copy SGD would overwrite global_vec.
    vector_to_parameters(global_vec.clone(), model.parameters())
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    n = len(y)

    for _ in range(epochs):
        perm = torch.randperm(n, generator=generator).to(x.device)
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            opt.zero_grad()
            loss_fn(model(x[idx]), y[idx]).backward()
            opt.step()

    return parameters_to_vector(model.parameters()).detach() - global_vec
