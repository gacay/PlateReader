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


def available_fonts() -> List[Path]:
    """
    Find bold sans fonts on this machine.

    We start with the DejaVu copies inside matplotlib, which exist everywhere
    matplotlib is installed, then add common system fonts if they happen to be
    there. More fonts means more variety, but 1 is enough to run.
    """
    import matplotlib

    mpl_ttf = Path(matplotlib.__file__).parent / "mpl-data" / "fonts" / "ttf"
    candidates = [
        mpl_ttf / "DejaVuSans-Bold.ttf",
        mpl_ttf / "DejaVuSansMono-Bold.ttf",
        mpl_ttf / "DejaVuSans.ttf",
        mpl_ttf / "DejaVuSerif-Bold.ttf",
        # Linux
        Path("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
        Path("/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf"),
        Path("/usr/share/fonts/truetype/liberation/LiberationSansNarrow-Bold.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed-Bold.ttf"),
        # Windows
        Path("C:/Windows/Fonts/arialbd.ttf"),
        Path("C:/Windows/Fonts/ariblk.ttf"),          # Arial Black
        Path("C:/Windows/Fonts/consolab.ttf"),
        Path("C:/Windows/Fonts/impact.ttf"),
        Path("C:/Windows/Fonts/bahnschrift.ttf"),     # DIN-like, close to plate fonts
        Path("C:/Windows/Fonts/framd.ttf"),           # Franklin Gothic
        # macOS
        Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
        Path("/System/Library/Fonts/Supplemental/Arial Black.ttf"),
        Path("/System/Library/Fonts/Supplemental/Arial Narrow Bold.ttf"),
        Path("/System/Library/Fonts/Supplemental/Courier New Bold.ttf"),
        Path("/System/Library/Fonts/Supplemental/Impact.ttf"),
        Path("/System/Library/Fonts/HelveticaNeue.ttc"),
        Path("/System/Library/Fonts/SFNSMono.ttf"),
    ]
    found = [p for p in candidates if p.exists()]
    if not found:
        raise FileNotFoundError("No fonts found. Install matplotlib.")
    return found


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


def load_or_build(per_class: int = 500, seed: int = SEED) -> Tuple[np.ndarray, np.ndarray]:
    """Read the cached render if it exists, otherwise make it and cache it."""
    path = FONT_CHARS / f"font_chars_{per_class}.npz"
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
