"""
Stage 7: read one plate, end to end.

Picture in, plate text out, with a confidence for every character. This is the
function the upload screen and the webcam both call, so there is exactly one
reading path in the project.

Run:
    python -m src.infer data/plates/clean/clean_0000.png
    python -m src.infer some_plate.jpg --model mlp_emnist --expected 6
"""

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .config import (
    CLASS_TO_IDX, IDX_TO_CLASS, LOW_CONFIDENCE, MODELS as MODELS_DIR,
    NUM_CLASSES,
)
from .model import DEFAULT_MODEL, MODEL_NAMES, build_model, get_device
from .normalize import batch_normalize
from .segment import CharBox, segment_plate


# Class-index sets used to mask predictions per slot when a layout is known.
# CLASSES is "0-9A-Z" so digits are indices 0..9 and letters are 10..35.
_DIGIT_IDX = [CLASS_TO_IDX[c] for c in "0123456789"]
_LETTER_IDX = [CLASS_TO_IDX[c] for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"]


def _layout_mask(layout: str, device: torch.device) -> torch.Tensor:
    """
    Build a (len(layout), NUM_CLASSES) mask of allowed classes per position.

    A plate says slot 0 must be a letter and slot 3 must be a digit, so 'O' at
    slot 3 is impossible and '0' at slot 0 is impossible. Zeroing the softmax
    probability of impossible classes removes the whole 0/O, 1/I, 5/S, 2/Z,
    8/B family of confusions for free.
    """
    mask = torch.zeros((len(layout), NUM_CLASSES), device=device)
    for i, slot in enumerate(layout):
        if slot == "L":
            mask[i, _LETTER_IDX] = 1.0
        elif slot == "D":
            mask[i, _DIGIT_IDX] = 1.0
        else:                                 # any character allowed
            mask[i, :] = 1.0
    return mask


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


def load_model(name: str = DEFAULT_MODEL, device=None):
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
def classify_crops(crops: List[np.ndarray], model_name: str = DEFAULT_MODEL,
                   layout: Optional[str] = None):
    """
    Turn a list of character crops into predicted characters and confidences.

    The crops go through batch_normalize, which is the same stage 5 function the
    training data went through. That is what stops the two paths drifting apart.

    When `layout` is given and its length matches the number of crops, we mask
    the softmax so each slot only competes among its allowed classes ('L' can
    only be a letter, 'D' only a digit). This is the layout-aware decode and
    it removes the 0/O and 1/I confusions the model cannot solve on its own.
    """
    if not crops:
        return [], []

    model, device = load_model(model_name)
    batch = batch_normalize(crops)
    tensor = torch.from_numpy(batch).unsqueeze(1).to(device)

    logits = model(tensor)
    probs = F.softmax(logits, dim=1)

    if layout and len(layout) == probs.shape[0]:
        probs = probs * _layout_mask(layout, device)
        # Re-normalize so a confidence still reads as "share of the allowed
        # classes". A slot with one masked-in class then reports 1.0, which is
        # exactly right: given the layout, there is no ambiguity there.
        probs = probs / probs.sum(dim=1, keepdim=True).clamp(min=1e-12)

    best, idx = probs.max(dim=1)
    chars = [IDX_TO_CLASS[int(i)] for i in idx.cpu().numpy()]
    confs = [float(c) for c in best.cpu().numpy()]
    return chars, confs


def read_plate(image, model_name: str = DEFAULT_MODEL,
               expected: Optional[int] = None,
               robust: bool = False,
               locate: bool = False,
               layout: Optional[str] = None) -> PlateRead:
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

    `layout` is a string like "LLLDDD" that says which slots must be letters
    ('L') vs digits ('D'). When provided (and the number of found characters
    matches its length), the classifier masks impossible classes per slot. Use
    it whenever the plate format is known.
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
    chars, confs = classify_crops(seg.crops, model_name, layout=layout)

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
    parser.add_argument("--model", choices=MODEL_NAMES, default=DEFAULT_MODEL)
    parser.add_argument("--expected", type=int, default=None,
                        help="expected character count, turns on the fallback split")
    parser.add_argument("--robust", action="store_true",
                        help="real-world binarization: adaptive threshold + glare suppression")
    parser.add_argument("--locate", action="store_true",
                        help="find the plate rectangle first, then read only inside it")
    parser.add_argument("--layout", type=str, default=None,
                        help="slot pattern, e.g. LLLDDD. Restricts each slot to letters "
                             "or digits, killing 0/O, 1/I and similar confusions.")
    args = parser.parse_args()

    read = read_plate(args.image, args.model, args.expected,
                      robust=args.robust, locate=args.locate, layout=args.layout)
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
