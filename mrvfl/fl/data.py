"""Dataset loading and non-IID (Dirichlet) partitioning across vehicles.

Datasets are loaded once into plain tensors (no DataLoader); with these small
images that's simpler and faster than torchvision transforms.

Paper (Sec. VI): FashionMNIST, EMNIST, CIFAR-10; non-IID via Dirichlet with
concentration 0.1 (also 0.7 in Fig. 5).
"""

import numpy as np
import torch
from torchvision import datasets

# Per-dataset normalisation constants (standard values).
_STATS = {
    "fmnist": ((0.2860,), (0.3530,)),
    "emnist": ((0.1736,), (0.3317,)),
    "cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
}


def _to_tensor(images, dataset: str) -> torch.Tensor:
    """uint8 images -> normalised float tensor of shape [N, C, H, W]."""
    x = torch.as_tensor(np.asarray(images), dtype=torch.float32) / 255.0
    if x.dim() == 3:              # grayscale [N, H, W] -> [N, 1, H, W]
        x = x.unsqueeze(1)
    else:                         # CIFAR is stored [N, H, W, C] -> [N, C, H, W]
        x = x.permute(0, 3, 1, 2)
    mean, std = _STATS[dataset]
    mean = torch.tensor(mean).view(1, -1, 1, 1)
    std = torch.tensor(std).view(1, -1, 1, 1)
    return (x - mean) / std


def load_dataset(name: str, root: str = "./data", emnist_split: str = "digits"):
    """Download (if needed) and return (x_train, y_train, x_test, y_test, num_classes).

    emnist_split: the paper does not say which EMNIST split it used; Table I
    says "10 data categories", so we default to "digits" (10 classes).
    """
    if name == "fmnist":
        tr = datasets.FashionMNIST(root, train=True, download=True)
        te = datasets.FashionMNIST(root, train=False, download=True)
        xtr, xte = tr.data, te.data
    elif name == "emnist":
        tr = datasets.EMNIST(root, split=emnist_split, train=True, download=True)
        te = datasets.EMNIST(root, split=emnist_split, train=False, download=True)
        # torchvision's EMNIST images are stored transposed; flip them upright.
        xtr, xte = tr.data.transpose(1, 2), te.data.transpose(1, 2)
    elif name == "cifar10":
        tr = datasets.CIFAR10(root, train=True, download=True)
        te = datasets.CIFAR10(root, train=False, download=True)
        xtr, xte = tr.data, te.data
    else:
        raise ValueError(f"unknown dataset {name}")

    y_train = torch.as_tensor(np.asarray(tr.targets), dtype=torch.long)
    y_test = torch.as_tensor(np.asarray(te.targets), dtype=torch.long)
    num_classes = int(y_train.max().item()) + 1
    return _to_tensor(xtr, name), y_train, _to_tensor(xte, name), y_test, num_classes


def dirichlet_partition(labels: np.ndarray, num_clients: int, alpha: float,
                        rng: np.random.Generator, min_size: int = 10) -> list:
    """Split sample indices across clients with a per-class Dirichlet(alpha) draw.

    For each class we draw proportions p ~ Dir(alpha * 1) over clients and give
    each client that share of the class's samples. Small alpha (e.g. 0.1) means
    each client sees only a few classes and dataset sizes vary a lot, which is
    the "different in both amounts and types" setting described in the paper.

    With hundreds of vehicles and alpha = 0.1 some vehicles would receive
    (almost) nothing, so any vehicle below `min_size` samples is topped up with
    samples moved from the currently largest vehicle (assumption: the paper
    does not say how empty vehicles are handled).

    Returns: list of length num_clients, each a NumPy array of sample indices.
    """
    labels = np.asarray(labels)
    num_classes = labels.max() + 1
    client_idx = [[] for _ in range(num_clients)]
    for c in range(num_classes):
        idx_c = np.where(labels == c)[0]
        rng.shuffle(idx_c)
        p = rng.dirichlet(alpha * np.ones(num_clients))
        # Cut points along the shuffled class indices according to p.
        cuts = (np.cumsum(p) * len(idx_c)).astype(int)[:-1]
        for k, part in enumerate(np.split(idx_c, cuts)):
            client_idx[k].extend(part.tolist())

    for k in range(num_clients):
        while len(client_idx[k]) < min_size:
            donor = max(range(num_clients), key=lambda j: len(client_idx[j]))
            client_idx[k].append(client_idx[donor].pop())
    return [np.array(ix) for ix in client_idx]
