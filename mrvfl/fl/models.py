"""Neural networks used as the FL task model.

Paper (Sec. VI): "a two-layered CNN" for FashionMNIST and "LeNet" for EMNIST.
CIFAR-10 appears in Figs. 7 and 12 but its model is not specified, so we use a
small CNN of the same style. None of these models use BatchNorm, so the full
model state is just its parameters, which keeps FL aggregation simple.
"""

import torch.nn as nn


class CNN2(nn.Module):
    """Two conv layers + two FC layers (the classic FedAvg CNN, McMahan et al.)."""

    def __init__(self, in_channels: int = 1, num_classes: int = 10, img_size: int = 28):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),
        )
        flat = 64 * (img_size // 4) ** 2
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(flat, 512), nn.ReLU(), nn.Linear(512, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class LeNet5(nn.Module):
    """LeNet-5 (LeCun et al.), adapted to 28x28 inputs with padding on conv1."""

    def __init__(self, in_channels: int = 1, num_classes: int = 10, img_size: int = 28):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 6, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(6, 16, 5), nn.ReLU(), nn.MaxPool2d(2),
        )
        side = (img_size // 2 - 4) // 2          # 28 -> 14 -> 10 -> 5
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * side * side, 120), nn.ReLU(),
            nn.Linear(120, 84), nn.ReLU(),
            nn.Linear(84, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def build_model(name: str, in_channels: int, num_classes: int, img_size: int) -> nn.Module:
    """Create a model by name: "cnn2" or "lenet5"."""
    models = {"cnn2": CNN2, "lenet5": LeNet5}
    if name not in models:
        raise ValueError(f"unknown model {name}")
    return models[name](in_channels, num_classes, img_size)
