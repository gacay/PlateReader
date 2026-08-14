"""
Stage 1: draw our own plate images.

We are not allowed to photograph plates belonging to other people, so we draw
them. Because we pick the text, we get the correct answer for free, and we can
turn the picture quality up and down on purpose to report accuracy by
condition.

Run:
    python -m src.generate_plates
    python -m src.generate_plates --per-condition 50 --layout LLLDDDD
"""

import argparse
import csv
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageEnhance

from .config import (
    CLASSES, CONDITIONS, PLATES, PLATE_CHAR_GAP, PLATE_FONT_SIZE, PLATE_H,
    PLATE_LAYOUT, PLATE_W, PLATES_PER_CONDITION, SEED,
)

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
DIGITS = "0123456789"


def find_font(size: int) -> ImageFont.FreeTypeFont:
    """
    Load a bold sans font.

    We use the copy of DejaVu Sans Bold that ships inside matplotlib. That
    means no font download step and the same glyphs on every machine, which
    matters because 5 people are running this on 3 operating systems.
    """
    import matplotlib
    from pathlib import Path

    candidates = [
        Path(matplotlib.__file__).parent / "mpl-data" / "fonts" / "ttf" / "DejaVuSans-Bold.ttf",
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        Path("C:/Windows/Fonts/arialbd.ttf"),
        Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
    ]
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size)
    raise FileNotFoundError(
        "No bold font found. Install matplotlib, or point find_font at a .ttf on your machine."
    )


def random_plate_text(layout: str = PLATE_LAYOUT, rng: random.Random = random) -> str:
    """Build one plate string. L means a letter, D means a digit."""
    out = []
    for slot in layout:
        if slot == "L":
            out.append(rng.choice(LETTERS))
        elif slot == "D":
            out.append(rng.choice(DIGITS))
        else:
            out.append(rng.choice(CLASSES))
    return "".join(out)


def draw_plate(text: str, font: ImageFont.FreeTypeFont) -> Image.Image:
    """
    Draw one clean plate: black characters on a white background.

    Characters are placed one at a time instead of as a single string so we
    control the gap between them. Too small a gap and the characters touch,
    which breaks the cutting step in stage 4.
    """
    img = Image.new("L", (PLATE_W, PLATE_H), color=255)
    draw = ImageDraw.Draw(img)

    widths = []
    for ch in text:
        box = draw.textbbox((0, 0), ch, font=font)
        widths.append(box[2] - box[0])

    total = sum(widths) + PLATE_CHAR_GAP * (len(text) - 1)
    x = (PLATE_W - total) // 2

    for ch, w in zip(text, widths):
        box = draw.textbbox((0, 0), ch, font=font)
        # textbbox can report a non-zero origin, so subtract it to sit flush
        y = (PLATE_H - (box[3] - box[1])) // 2 - box[1]
        draw.text((x - box[0], y), ch, font=font, fill=0)
        x += w + PLATE_CHAR_GAP

    return img


def apply_condition(img: Image.Image, condition: str, rng: random.Random) -> Image.Image:
    """
    Degrade a clean plate in one specific way.

    Each condition isolates one real-world problem so the results table can say
    which one hurts us most, instead of mixing them all together.
    """
    if condition == "clean":
        return img

    if condition == "blurred":
        return img.filter(ImageFilter.GaussianBlur(radius=1.5))

    if condition == "noisy":
        arr = np.asarray(img).astype(np.float32)
        noise = np.random.default_rng(rng.randint(0, 2**31)).normal(0, 15, arr.shape)
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        return Image.fromarray(arr, mode="L")

    if condition == "tilted":
        angle = rng.uniform(-8, 8)
        return img.rotate(angle, resample=Image.BICUBIC, fillcolor=255, expand=False)

    if condition == "dim":
        out = ImageEnhance.Brightness(img).enhance(0.5)
        return ImageEnhance.Contrast(out).enhance(0.6)

    raise ValueError(f"Unknown condition: {condition}")


def generate(per_condition: int = PLATES_PER_CONDITION,
             layout: str = PLATE_LAYOUT,
             seed: int = SEED) -> None:
    """Write every condition folder plus a labels.csv next to it."""
    rng = random.Random(seed)
    font = find_font(PLATE_FONT_SIZE)

    manifest_path = PLATES / "labels.csv"
    rows = []

    for condition in CONDITIONS:
        folder = PLATES / condition
        folder.mkdir(parents=True, exist_ok=True)

        for i in range(per_condition):
            text = random_plate_text(layout, rng)
            clean = draw_plate(text, font)
            img = apply_condition(clean, condition, rng)

            name = f"{condition}_{i:04d}.png"
            img.save(folder / name)
            rows.append({"condition": condition, "file": f"{condition}/{name}", "text": text})

        print(f"{condition:>8}: {per_condition} plates written to {folder}")

    with open(manifest_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["condition", "file", "text"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n{len(rows)} plates total. Labels written to {manifest_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate plate images with known text.")
    parser.add_argument("--per-condition", type=int, default=PLATES_PER_CONDITION)
    parser.add_argument("--layout", type=str, default=PLATE_LAYOUT,
                        help="L for a letter, D for a digit. Example: LLLDDD")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    generate(args.per_condition, args.layout, args.seed)


if __name__ == "__main__":
    main()
