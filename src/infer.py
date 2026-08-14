"""
Stage 7: read one plate, end to end.

Picture in, plate text out, with a confidence for every character. This is the
function the upload screen and the webcam both call, so there is exactly one
reading path in the project.

Run:
    python -m src.infer data/plates/clean/clean_0000.png
    python -m src.infer some_plate.jpg --model mlp --expected 6
"""

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
import torch

from .config import IDX_TO_CLASS, LOW_CONFIDENCE, MODELS as MODELS_DIR
from .model import build_model, get_device
from .normalize import batch_normalize
from .segment import CharBox, segment_plate


@dataclass
class PlateRead:
    """Everything one read produced. The screens render this object directly."""
    text: str
    confidences: List[float]
    boxes: List[CharBox] = field(default_factory=list)
    crops: List[np.ndarray] = field(default_factory=list)
    binary: Optional[np.ndarray] = None
    used_fallback: bool = False
    row_band: Optional[tuple] = None
    plate_rect: Optional[tuple] = None

    @property
    def plate_confidence(self) -> float:
        """
        The lowest character confidence on the plate.

        We use the minimum, not the average. One weak character is enough to
        send the wrong bill, and an average would hide it behind 5 strong ones.
        """
        return min(self.confidences) if self.confidences else 0.0

    @property
    def mean_confidence(self) -> float:
        """The average, kept because it is useful for the error analysis."""
        return float(np.mean(self.confidences)) if self.confidences else 0.0

    @property
    def flagged(self) -> List[int]:
        """Positions whose confidence sits below the low confidence line."""
        return [i for i, c in enumerate(self.confidences) if c < LOW_CONFIDENCE]

    def display(self) -> str:
        """Plate text with any weak character wrapped in brackets."""
        return "".join(
            f"[{ch}]" if i in self.flagged else ch
            for i, ch in enumerate(self.text)
        )


_CACHE = {}


def load_model(name: str = "cnn", device=None):
    """
    Load trained weights once and keep them in memory.

    The webcam calls this on every frame. Reading a file from disk 30 times a
    second would make the demo crawl.
    """
    device = device or get_device()
    key = (name, str(device))
    if key in _CACHE:
        return _CACHE[key]

    path = MODELS_DIR / f"{name}.pt"
    if not path.exists():
        raise SystemExit(
            f"No weights at {path}.\nTrain first: python -m src.train --model {name}"
        )
    model = build_model(name).to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    _CACHE[key] = (model, device)
    return model, device


@torch.no_grad()
def classify_crops(crops: List[np.ndarray], model_name: str = "cnn"):
    """
    Turn a list of character crops into predicted characters and confidences.

    The crops go through batch_normalize, which is the same stage 5 function the
    training data went through. That is what stops the two paths drifting apart.
    """
    if not crops:
        return [], []

    model, device = load_model(model_name)
    batch = batch_normalize(crops)
    tensor = torch.from_numpy(batch).unsqueeze(1).to(device)

    log_probs = model(tensor)
    probs = torch.exp(log_probs)              # log_softmax back to plain probability
    best, idx = probs.max(dim=1)

    chars = [IDX_TO_CLASS[int(i)] for i in idx.cpu().numpy()]
    confs = [float(c) for c in best.cpu().numpy()]
    return chars, confs


def read_plate(image, model_name: str = "cnn",
               expected: Optional[int] = None,
               robust: bool = False,
               locate: bool = False) -> PlateRead:
    """
    Run stages 3 through 7 on one plate picture.

    `image` may be a file path, a grayscale array, or a colour array, so the
    upload screen and the webcam can both hand it whatever they already have.

    `robust` turns on the real-world binarization profile: the adaptive
    threshold plus glare (specular) suppression. Testing showed this pair
    recovers glare and gradient captures while leaving clean plates unchanged;
    illumination flattening and CLAHE are also implemented in to_binary but are
    left out of the bundle because they over-processed high-contrast plates. It
    is off by default so files and the generated-plate scoring are unchanged, and
    the webcam turns it on for live captures under uneven light.

    `locate` first finds the plate rectangle inside the crop and reads only
    there, which stops the fingers and background around a hand-held plate from
    being read as characters. If no plate is found it reads the whole crop, so it
    never regresses. Also off by default; the webcam turns it on.
    """
    if isinstance(image, (str, Path)):
        gray = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(f"Could not read {image}")
    else:
        gray = np.asarray(image)
        if gray.ndim == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)

    seg = segment_plate(gray, expected=expected, adaptive=robust,
                        suppress_specular=robust, locate=locate)
    chars, confs = classify_crops(seg.crops, model_name)

    return PlateRead(
        text="".join(chars),
        confidences=confs,
        boxes=seg.boxes,
        crops=seg.crops,
        binary=seg.binary,
        used_fallback=seg.used_fallback,
        row_band=seg.row_band,
        plate_rect=seg.plate_rect,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Read one plate image.")
    parser.add_argument("image", type=str)
    parser.add_argument("--model", choices=["mlp", "cnn", "cnn_font"], default="cnn")
    parser.add_argument("--expected", type=int, default=None,
                        help="expected character count, turns on the fallback split")
    parser.add_argument("--robust", action="store_true",
                        help="real-world binarization: adaptive threshold + glare suppression")
    parser.add_argument("--locate", action="store_true",
                        help="find the plate rectangle first, then read only inside it")
    args = parser.parse_args()

    read = read_plate(args.image, args.model, args.expected,
                      robust=args.robust, locate=args.locate)
    print(f"Read:              {read.display()}")
    print(f"Characters found:  {len(read.text)}")
    print(f"Plate confidence:  {read.plate_confidence:.3f} (lowest character)")
    print(f"Mean confidence:   {read.mean_confidence:.3f}")
    if read.used_fallback:
        print("Note: the equal-column fallback was used, so this read is less trustworthy.")
    print()
    for i, (ch, c) in enumerate(zip(read.text, read.confidences)):
        mark = "  <- low" if c < LOW_CONFIDENCE else ""
        print(f"  {i}: {ch}  {c:.3f}{mark}")


if __name__ == "__main__":
    main()
