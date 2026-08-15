"""
Stage 6: the character classifier.

Two networks live here.

PlateMLP is the network the team already had working on MNIST, with the last
layer widened from 10 outputs to 36. It exists so we get a real accuracy number
on day 2 instead of day 6.

PlateCNN is the one we expect to ship. Convolution keeps the shape of the
character instead of flattening it away, which usually beats a plain network on
images by a wide margin.

Both return raw logits and pair with CrossEntropyLoss (log_softmax + NLLLoss
in one, more numerically stable). infer.py runs softmax explicitly to turn
the logits into confidences.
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
        return self.output(x)


class PlateCNN(nn.Module):
    """
    2 conv blocks (conv -> batchnorm -> relu -> pool), then 2 fully connected
    layers.

    conv1 learns edges and strokes. conv2 combines them into parts of
    characters, like the closed loop in an 8. Pooling AFTER each conv (not
    just once at the end) cuts the picture to 7x7 before the flatten, which
    shrinks the fc1 matrix from 1.6M parameters to ~400k. Fewer parameters,
    less overfitting, faster training.

    Batch normalization after each conv keeps activations well-scaled through
    training. It usually gives a percent or two on top of a plain conv stack
    and is essentially free.

    Dropout turns off a share of the neurons during training so the network
    cannot lean on any single one. It is switched off automatically at
    evaluation time by model.eval().
    """

    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool = nn.MaxPool2d(2, 2)
        self.drop1 = nn.Dropout(0.25)
        # After two pool steps the 28x28 input is 7x7, times 64 channels
        self.fc1 = nn.Linear(64 * (IMG_SIZE // 4) * (IMG_SIZE // 4), 128)
        self.drop2 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = x.view(-1, 1, IMG_SIZE, IMG_SIZE)
        x = self.pool(F.relu(self.bn1(self.conv1(x))))    # 28 -> 14
        x = self.pool(F.relu(self.bn2(self.conv2(x))))    # 14 -> 7
        x = self.drop1(x)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.drop2(x)
        return self.fc2(x)


# We train four models on purpose. They pair each of the two architectures with
# each of the two training sets, so the results table answers one clean question:
# for reading plate characters, does the network shape matter more, or the data it
# learned from? The name is always {architecture}_{data}.
#
#   mlp_emnist       MLP  trained on EMNIST handwriting  (chars_emnist.npz)
#   cnn_emnist       CNN  trained on EMNIST handwriting  (chars_emnist.npz)
#   mlp_plate_font   MLP  trained on plate-font letters  (chars_plate_font.npz)
#   cnn_plate_font   CNN  trained on plate-font letters  (chars_plate_font.npz)
#
# The two "emnist" models learn from handwritten characters; the two "plate_font"
# models learn from characters rendered in the real licence-plate typeface. The
# gap between the two columns is the whole point: handwriting does not transfer to
# printed plates the way a plate font does.
ARCHITECTURE = {
    "mlp_emnist": PlateMLP,
    "cnn_emnist": PlateCNN,
    "mlp_plate_font": PlateMLP,
    "cnn_plate_font": PlateCNN,
}

# The dataset each model trains on, relative to data/processed. Built by
# emnist_loader.py (--emnist and --plate).
DATASET_FOR_MODEL = {
    "mlp_emnist": "chars_emnist.npz",
    "cnn_emnist": "chars_emnist.npz",
    "mlp_plate_font": "chars_plate_font.npz",
    "cnn_plate_font": "chars_plate_font.npz",
}

# One list every other module imports for its --model choices, so the set of
# models is defined here and nowhere else.
MODEL_NAMES = list(ARCHITECTURE)

# The reader we recommend and default to everywhere: the CNN trained on the plate
# font. It is the one that actually reads real plates well.
DEFAULT_MODEL = "cnn_plate_font"


def build_model(name: str = DEFAULT_MODEL, num_classes: int = NUM_CLASSES) -> nn.Module:
    """Create a model by name. Raises on an unknown name rather than guessing."""
    if name not in ARCHITECTURE:
        raise ValueError(f"Unknown model '{name}'. Choose from: {MODEL_NAMES}")
    return ARCHITECTURE[name](num_classes)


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
