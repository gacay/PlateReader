"""
Stage 6: the character classifier.

Two networks live here.

PlateMLP is the network the team already had working on MNIST, with the last
layer widened from 10 outputs to 36. It exists so we get a real accuracy number
on day 2 instead of day 6.

PlateCNN is the one we expect to ship. Convolution keeps the shape of the
character instead of flattening it away, which usually beats a plain network on
images by a wide margin.

Both end in log_softmax and pair with NLLLoss.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import IMG_SIZE, NUM_CLASSES


class PlateMLP(nn.Module):
    """
    784 -> 128 -> 64 -> 36, fully connected, ReLU between layers.

    Every pixel connects to every neuron, so the network has no idea which
    pixels sit next to each other. That is the main thing PlateCNN fixes.
    """

    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.input = nn.Linear(IMG_SIZE * IMG_SIZE, 128)
        self.hidden = nn.Linear(128, 64)
        self.output = nn.Linear(64, num_classes)

    def forward(self, x):
        x = x.view(-1, IMG_SIZE * IMG_SIZE)
        x = F.relu(self.input(x))
        x = F.relu(self.hidden(x))
        return F.log_softmax(self.output(x), dim=1)


class PlateCNN(nn.Module):
    """
    2 convolution layers, pooling, then 2 fully connected layers.

    conv1 learns edges and strokes. conv2 combines them into parts of
    characters, like the closed loop in an 8. Pooling halves the picture to 14
    by 14, which cuts the work and makes the network less fussy about a
    character sitting 1 pixel to the left.

    Dropout turns off a share of the neurons during training so the network
    cannot lean on any single one. It is switched off automatically at
    evaluation time by model.eval().
    """

    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.drop1 = nn.Dropout(0.25)
        self.fc1 = nn.Linear(64 * (IMG_SIZE // 2) * (IMG_SIZE // 2), 128)
        self.drop2 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = x.view(-1, 1, IMG_SIZE, IMG_SIZE)
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        x = self.drop1(x)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.drop2(x)
        return F.log_softmax(self.fc2(x), dim=1)


# cnn_font is the same PlateCNN architecture as cnn. What makes it the "plate
# font" specialist is its training data, not its shape: it trains on a font-heavy
# dataset (data/processed/chars_font.npz) that emphasises printed fonts over
# EMNIST handwriting. See train.py and emnist_loader.py.
MODELS = {"mlp": PlateMLP, "cnn": PlateCNN, "cnn_font": PlateCNN}

# The dataset each model trains on, relative to data/processed.
DATASET_FOR_MODEL = {"cnn_font": "chars_font.npz"}   # everything else: chars.npz


def build_model(name: str = "cnn", num_classes: int = NUM_CLASSES) -> nn.Module:
    """Create a model by name. Raises on an unknown name rather than guessing."""
    if name not in MODELS:
        raise ValueError(f"Unknown model '{name}'. Choose from: {list(MODELS)}")
    return MODELS[name](num_classes)


def count_parameters(model: nn.Module) -> int:
    """How many numbers the model learns. Asked about at the demo."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_device() -> torch.device:
    """
    Pick the best device available.

    The team runs a mix of machines, so this checks for an NVIDIA GPU, then
    Apple silicon, then falls back to the CPU. Everything in this project runs
    fine on a CPU.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
