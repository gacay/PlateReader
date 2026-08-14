"""
Stage 2: turn the raw EMNIST ByClass archives into a 36 class dataset.

Three things about EMNIST will cost you a day if you find them late. All three
are handled here.

1. The images are stored transposed compared to MNIST. If your characters look
   sideways, this is why. load_images fixes it and assert_orientation proves
   the fix is still in place.
2. ByClass keeps the natural frequency of English text, so there is plenty of E
   and almost no Q. Plate characters are close to even. balance_classes deals
   with it.
3. EMNIST is handwriting and plates are printed. That gap is not closed here.
   See fonts_dataset.py.

Run:
    python -m src.emnist_loader --download
    python -m src.emnist_loader --build
"""

import argparse
import gzip
import hashlib
import shutil
import zipfile
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

from .config import (
    CLASS_TO_IDX, CLASSES, NUM_CLASSES, PROCESSED, RAW, SEED,
    TEST_FRACTION, VAL_FRACTION,
)

# The official archive. It is a single zip holding every EMNIST split.
EMNIST_ZIP_URL = "https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip"

FILES = {
    "train_images": "emnist-byclass-train-images-idx3-ubyte.gz",
    "train_labels": "emnist-byclass-train-labels-idx1-ubyte.gz",
    "test_images": "emnist-byclass-test-images-idx3-ubyte.gz",
    "test_labels": "emnist-byclass-test-labels-idx1-ubyte.gz",
}

# EMNIST ByClass label order: 0-9, then A-Z, then a-z. Index 0..61.
BYCLASS_ORDER = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"


# ---------------------------------------------------------------------------
# Getting the files
# ---------------------------------------------------------------------------
def download(force: bool = False) -> None:
    """
    Fetch the EMNIST zip and pull out the 4 ByClass files we need.

    If the download fails, the message tells you exactly which files to place in
    data/raw by hand. That matters because 5 people on 3 operating systems will
    hit at least one network problem.
    """
    import urllib.request

    missing = [n for n in FILES.values() if not (RAW / n).exists()]
    if not missing and not force:
        print("All 4 EMNIST files are already in data/raw. Nothing to do.")
        return

    zip_path = RAW / "emnist_gzip.zip"
    if not zip_path.exists() or force:
        print(f"Downloading EMNIST from {EMNIST_ZIP_URL}")
        print("This is about 550 MB and takes a few minutes.")
        try:
            urllib.request.urlretrieve(EMNIST_ZIP_URL, zip_path)
        except Exception as exc:  # network blocked, mirror down, proxy, and so on
            raise SystemExit(
                f"\nDownload failed: {exc}\n\n"
                f"Download the archive by hand from:\n  {EMNIST_ZIP_URL}\n\n"
                f"Then place these 4 files directly in {RAW}:\n  "
                + "\n  ".join(FILES.values())
            )

    print("Extracting the 4 ByClass files")
    with zipfile.ZipFile(zip_path) as zf:
        names = {Path(n).name: n for n in zf.namelist()}
        for target in FILES.values():
            if target not in names:
                raise SystemExit(f"{target} is not inside the archive. Check the download.")
            with zf.open(names[target]) as src, open(RAW / target, "wb") as dst:
                shutil.copyfileobj(src, dst)

    verify_files()


def verify_files() -> None:
    """Print the size and a short checksum of each file so damage is obvious."""
    for key, name in FILES.items():
        path = RAW / name
        if not path.exists():
            raise SystemExit(f"Missing: {path}\nRun: python -m src.emnist_loader --download")
        digest = hashlib.md5(path.read_bytes()).hexdigest()[:12]
        print(f"  {name:<48} {path.stat().st_size / 1e6:>8.1f} MB  md5:{digest}")


# ---------------------------------------------------------------------------
# Reading the IDX format
# ---------------------------------------------------------------------------
def load_images(path: Path) -> np.ndarray:
    """
    Read an IDX image file and put the images the right way up.

    The first 16 bytes are a header: a magic number, the image count, the row
    count, and the column count. Everything after that is raw pixel bytes.

    The transpose is the fix for problem 1 at the top of this file. EMNIST
    stores each image rotated 90 degrees and mirrored compared to MNIST, so we
    swap the last 2 axes to put it back.
    """
    with gzip.open(path, "rb") as fh:
        fh.read(16)
        data = np.frombuffer(fh.read(), dtype=np.uint8)
    images = data.reshape(-1, 28, 28)
    return np.transpose(images, (0, 2, 1))


def load_labels(path: Path) -> np.ndarray:
    """Read an IDX label file. The header is 8 bytes, then one byte per label."""
    with gzip.open(path, "rb") as fh:
        fh.read(8)
        return np.frombuffer(fh.read(), dtype=np.uint8).copy()


def assert_orientation(images: np.ndarray, labels: np.ndarray) -> None:
    """
    Prove the characters are upright, so the fix cannot quietly disappear.

    A digit 1 has almost all of its ink in the middle columns. If the images
    were still sideways, that ink would sit in the middle rows instead. This
    check compares the two and raises if the picture is on its side.
    """
    ones = images[labels == BYCLASS_ORDER.index("1")]
    if len(ones) < 20:
        return
    sample = ones[:200].astype(np.float32)
    col_spread = sample.sum(axis=1).std(axis=1).mean()   # spread across columns
    row_spread = sample.sum(axis=2).std(axis=1).mean()   # spread across rows
    if col_spread <= row_spread:
        raise AssertionError(
            "EMNIST images look sideways. The transpose in load_images was removed or doubled."
        )


# ---------------------------------------------------------------------------
# Class handling
# ---------------------------------------------------------------------------
def filter_to_plate_classes(images: np.ndarray, labels: np.ndarray,
                            fold_lowercase: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """
    Keep the 36 classes a plate can contain and relabel them 0 to 35.

    Lowercase letters are folded into their capital by default. A lowercase a
    is still an A on a plate, and folding gives the rare letters more samples,
    which helps problem 2. Set fold_lowercase to False to drop them instead.
    """
    new_labels = np.full(len(labels), -1, dtype=np.int64)
    for old_idx, char in enumerate(BYCLASS_ORDER):
        upper = char.upper()
        if upper not in CLASS_TO_IDX:
            continue
        if char.islower() and not fold_lowercase:
            continue
        new_labels[labels == old_idx] = CLASS_TO_IDX[upper]

    keep = new_labels >= 0
    return images[keep], new_labels[keep]


def class_counts(labels: np.ndarray) -> Dict[str, int]:
    """How many samples each of the 36 classes has. Q and X are the ones to watch."""
    counts = np.bincount(labels, minlength=NUM_CLASSES)
    return {CLASSES[i]: int(counts[i]) for i in range(NUM_CLASSES)}


def balance_classes(images: np.ndarray, labels: np.ndarray,
                    target: int = None, seed: int = SEED) -> Tuple[np.ndarray, np.ndarray]:
    """
    Even out the class counts by capping the common ones and repeating the rare
    ones.

    Plate characters are close to uniform, so a model that has seen 40,000 E and
    900 Q will guess E far too often. The target defaults to the median count,
    which caps the giants without inventing too many copies of the rare classes.
    """
    rng = np.random.default_rng(seed)
    counts = np.bincount(labels, minlength=NUM_CLASSES)
    present = counts[counts > 0]
    if target is None:
        target = int(np.median(present))

    picked = []
    for cls in range(NUM_CLASSES):
        idx = np.where(labels == cls)[0]
        if len(idx) == 0:
            continue
        replace = len(idx) < target
        picked.append(rng.choice(idx, size=target, replace=replace))

    order = rng.permutation(np.concatenate(picked))
    return images[order], labels[order]


def split(images: np.ndarray, labels: np.ndarray,
          val_frac: float = VAL_FRACTION, test_frac: float = TEST_FRACTION,
          seed: int = SEED):
    """
    Cut the data into train, validation, and test sets.

    The seed is fixed so two runs give the same split. Without that, a model
    that looks better than another might just have had an easier test set.
    """
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(labels))
    n_test = int(len(order) * test_frac)
    n_val = int(len(order) * val_frac)

    test_idx = order[:n_test]
    val_idx = order[n_test:n_test + n_val]
    train_idx = order[n_test + n_val:]

    return (
        (images[train_idx], labels[train_idx]),
        (images[val_idx], labels[val_idx]),
        (images[test_idx], labels[test_idx]),
    )


# ---------------------------------------------------------------------------
# Build step
# ---------------------------------------------------------------------------
def build(fold_lowercase: bool = True, balance: bool = True,
          with_fonts: bool = True, fonts_only: bool = False,
          per_class: int = 500, target: int = None, seed: int = SEED,
          out_name: str = "chars.npz") -> None:
    """
    Run the whole of stage 2 and write the tensors to data/processed.

    This is the one command in the README that rebuilds the dataset.

    fonts_only skips EMNIST entirely and trains on rendered characters. It is
    there so the rest of the pipeline can be tested while the 550 MB EMNIST
    download is still running. A fonts-only model is not the deliverable.
    """
    if fonts_only:
        from .fonts_dataset import load_or_build
        print("Fonts-only build. EMNIST is not used.")
        images, labels = load_or_build(per_class, seed)
        (tr_x, tr_y), (va_x, va_y), (te_x, te_y) = split(images, labels, seed=seed)
        print(f"  train {len(tr_y)}, validation {len(va_y)}, test {len(te_y)}")
        out = PROCESSED / out_name
        np.savez_compressed(out, train_x=tr_x, train_y=tr_y,
                            val_x=va_x, val_y=va_y, test_x=te_x, test_y=te_y)
        print(f"\nWritten to {out}")
        return

    verify_files()

    print("\nLoading EMNIST")
    train_x = load_images(RAW / FILES["train_images"])
    train_y = load_labels(RAW / FILES["train_labels"])
    test_x = load_images(RAW / FILES["test_images"])
    test_y = load_labels(RAW / FILES["test_labels"])
    assert_orientation(train_x, train_y)
    print(f"  raw train: {train_x.shape}, raw test: {test_x.shape}")

    images = np.concatenate([train_x, test_x])
    labels = np.concatenate([train_y, test_y])

    images, labels = filter_to_plate_classes(images, labels, fold_lowercase)
    print(f"  after keeping 36 classes: {images.shape}")

    counts = class_counts(labels)
    rare = sorted(counts.items(), key=lambda kv: kv[1])[:5]
    print("  rarest classes before balancing:", ", ".join(f"{c}={n}" for c, n in rare))

    if with_fonts:
        from .fonts_dataset import load_or_build
        font_x, font_y = load_or_build(per_class, seed)
        images = np.concatenate([images, font_x])
        labels = np.concatenate([labels, font_y])
        print(f"  after adding printed font characters: {images.shape}")

    if balance:
        images, labels = balance_classes(images, labels, target=target, seed=seed)
        print(f"  after balancing: {images.shape}")

    (tr_x, tr_y), (va_x, va_y), (te_x, te_y) = split(images, labels, seed=seed)
    print(f"  train {len(tr_y)}, validation {len(va_y)}, test {len(te_y)}")

    out = PROCESSED / out_name
    np.savez_compressed(out, train_x=tr_x, train_y=tr_y,
                        val_x=va_x, val_y=va_y, test_x=te_x, test_y=te_y)
    print(f"\nWritten to {out}")


def load_processed(name: str = "chars.npz"):
    """Read back what build() wrote. Raises a clear error if it is missing."""
    path = PROCESSED / name
    if not path.exists():
        hint = "--font-model" if name == "chars_font.npz" else "--build"
        raise SystemExit(
            f"{path} not found.\nRun: python -m src.emnist_loader {hint}"
        )
    d = np.load(path)
    return (d["train_x"], d["train_y"]), (d["val_x"], d["val_y"]), (d["test_x"], d["test_y"])


def main() -> None:
    parser = argparse.ArgumentParser(description="EMNIST download and dataset build.")
    parser.add_argument("--download", action="store_true", help="fetch the raw archives")
    parser.add_argument("--build", action="store_true", help="build data/processed/chars.npz")
    parser.add_argument("--no-fonts", action="store_true", help="skip printed font characters")
    parser.add_argument("--no-balance", action="store_true", help="skip class balancing")
    parser.add_argument("--drop-lowercase", action="store_true",
                        help="drop lowercase instead of folding into capitals")
    parser.add_argument("--fonts-only", action="store_true",
                        help="build from rendered fonts alone, for testing before EMNIST arrives")
    parser.add_argument("--font-model", action="store_true",
                        help="build data/processed/chars_font.npz, a font-heavy set of "
                             "printed characters for the CNN (Plate Font) model")
    parser.add_argument("--per-class", type=int, default=500,
                        help="rendered samples per class when fonts are used")
    parser.add_argument("--target", type=int, default=None,
                        help="cap/floor each class to this many samples when balancing "
                             "(default: the median count). Lower it to train faster on real EMNIST.")
    args = parser.parse_args()

    if args.download:
        download()
    if args.font_model:
        # Printed-font specialist dataset: rendered fonts only, more per class.
        per_class = args.per_class if args.per_class != 500 else 900
        build(fonts_only=True, per_class=per_class, out_name="chars_font.npz")
    if args.build or args.fonts_only:
        build(fold_lowercase=not args.drop_lowercase,
              balance=not args.no_balance,
              with_fonts=not args.no_fonts,
              fonts_only=args.fonts_only,
              per_class=args.per_class,
              target=args.target)
    if not any([args.download, args.build, args.fonts_only, args.font_model]):
        parser.print_help()


if __name__ == "__main__":
    main()
