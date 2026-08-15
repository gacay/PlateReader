"""
Stage 2, second half: render printed characters.

EMNIST is handwriting. Plates are printed. A model trained only on handwriting
does badly on plate type, which is spike A in the kickoff document.

This module renders each of the 36 classes in several fonts, with small random
changes, and hands them back in the same shape as the EMNIST arrays so the two
sets can simply be stacked.

Run:
    python -m src.fonts_dataset --per-class 500
"""

import argparse
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .config import CLASSES, FONT_CHARS, NUM_CLASSES, SEED

RENDER_SIZE = 64  # rendered large, then handed to normalize_char like any crop


PLATE_FONT = "assets/fonts/LicensePlateUSA.ttf"


def available_fonts() -> List[Path]:
    """
    The font the character training set is rendered in: the real plate typeface.

    We train the plate models on the exact licence-plate font, and nothing else.
    Generic sans fonts (DejaVu, Arial) were removed on purpose: a handwriting
    baseline already comes from EMNIST, and mixing in generic printed fonts only
    blurred the comparison we care about (handwriting vs real plate lettering).

    Returns a one-item list so callers that expect several fonts still work.
    Raises if the .ttf is missing, because there is no sensible fallback: the
    whole point of these models is that they learn this font.
    """
    from .config import ROOT

    plate_font = ROOT / PLATE_FONT
    if not plate_font.exists():
        raise FileNotFoundError(
            f"Plate font not found at {plate_font}.\n"
            "Put LicensePlateUSA.ttf in assets/fonts/ (see assets/fonts/NOTICE.md)."
        )
    return [plate_font]


def render_char(char: str, font_path: Path, size: int, rng: np.random.Generator) -> np.ndarray:
    """
    Draw one character, white on black, with a small random wobble.

    The wobble matters. Without it every sample of a given class in a given
    font is pixel identical, and the model memorises 36 pictures instead of
    learning 36 shapes.
    """
    canvas = RENDER_SIZE
    img = Image.new("L", (canvas, canvas), color=0)
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(str(font_path), size)

    box = draw.textbbox((0, 0), char, font=font)
    w, h = box[2] - box[0], box[3] - box[1]
    x = (canvas - w) // 2 - box[0] + int(rng.integers(-2, 3))
    y = (canvas - h) // 2 - box[1] + int(rng.integers(-2, 3))
    draw.text((x, y), char, font=font, fill=255)

    # Squeeze the width sometimes. Real plate fonts are tall and condensed, far
    # narrower than DejaVu or Arial, so a plate M or V arrives much thinner than
    # anything the model would otherwise see. normalize_char preserves aspect
    # ratio (on purpose, so a 1 does not become an 8), which means a narrow letter
    # stays narrow all the way to the model. Without narrow samples in training,
    # a condensed V collapses to a Y and a condensed M to an X or H. Rendering
    # each class at a range of widths puts those shapes in distribution.
    squeeze = float(rng.uniform(0.55, 1.0))
    if squeeze < 0.98:
        new_w = max(1, int(round(canvas * squeeze)))
        narrowed = img.resize((new_w, canvas), resample=Image.BILINEAR)
        img = Image.new("L", (canvas, canvas), color=0)
        img.paste(narrowed, ((canvas - new_w) // 2, 0))

    angle = float(rng.uniform(-7, 7))
    img = img.rotate(angle, resample=Image.BICUBIC, fillcolor=0)

    if rng.random() < 0.5:
        img = img.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.3, 1.2))))

    arr = np.asarray(img).astype(np.float32)
    if rng.random() < 0.4:
        arr = np.clip(arr + rng.normal(0, 12, arr.shape), 0, 255)

    return arr.astype(np.uint8)


def build(per_class: int = 500, seed: int = SEED) -> Tuple[np.ndarray, np.ndarray]:
    """
    Render `per_class` samples for each of the 36 classes.

    Every rendered character goes through normalize_char, the same function the
    live camera path uses, so these samples are already in the model's format.
    """
    from .normalize import normalize_char

    rng = np.random.default_rng(seed)
    fonts = available_fonts()
    sizes = [34, 40, 46, 52]

    images = np.zeros((per_class * NUM_CLASSES, 28, 28), dtype=np.uint8)
    labels = np.zeros(per_class * NUM_CLASSES, dtype=np.int64)

    k = 0
    for cls_idx, char in enumerate(CLASSES):
        for _ in range(per_class):
            font_path = fonts[int(rng.integers(0, len(fonts)))]
            size = sizes[int(rng.integers(0, len(sizes)))]
            raw = render_char(char, font_path, size, rng)
            norm = normalize_char(raw)          # values land near -1 to 1
            # Store as bytes to match the EMNIST arrays. train.py rescales both
            # the same way, so nothing is lost.
            back = np.clip((norm * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
            images[k] = back
            labels[k] = cls_idx
            k += 1

    print(f"Rendered {k} characters from {len(fonts)} fonts")
    return images, labels


def _font_tag() -> str:
    """A short id for the current training font, used in the cache filename so a
    font switch makes a new cache instead of silently reusing the old renders."""
    stem = available_fonts()[0].stem.lower()
    return "".join(c for c in stem if c.isalnum()) or "font"


def load_or_build(per_class: int = 500, seed: int = SEED) -> Tuple[np.ndarray, np.ndarray]:
    """Read the cached render if it exists, otherwise make it and cache it."""
    path = FONT_CHARS / f"font_chars_{_font_tag()}_{per_class}.npz"
    if path.exists():
        d = np.load(path)
        return d["images"], d["labels"]
    images, labels = build(per_class, seed)
    np.savez_compressed(path, images=images, labels=labels)
    print(f"Cached to {path}")
    return images, labels


def main() -> None:
    parser = argparse.ArgumentParser(description="Render printed characters for training.")
    parser.add_argument("--per-class", type=int, default=500)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    images, labels = load_or_build(args.per_class, args.seed)
    print(f"Shape: {images.shape}, classes: {len(np.unique(labels))}")


if __name__ == "__main__":
    main()
