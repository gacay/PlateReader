"""
Run the whole setup in one go.

    python scripts/setup_all.py
    python scripts/setup_all.py --fonts-only     # skip the 550 MB download
    python scripts/setup_all.py --skip-download  # files are already in data/raw

This is what a grader runs after cloning. Each step prints what it is doing and
stops on the first failure, so a broken step is obvious instead of silently
producing an empty dataset.
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(label: str, args: list) -> None:
    """Run one step and stop the whole script if it fails."""
    print("\n" + "=" * 70)
    print(f"  {label}")
    print("=" * 70)
    started = time.time()
    result = subprocess.run([sys.executable] + args, cwd=ROOT)
    if result.returncode != 0:
        raise SystemExit(f"\nStep failed: {label}\nFix this before going further.")
    print(f"  done in {time.time() - started:.0f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the data and train a model.")
    parser.add_argument("--fonts-only", action="store_true",
                        help="build from rendered fonts, skip EMNIST entirely")
    parser.add_argument("--skip-download", action="store_true",
                        help="EMNIST files are already in data/raw")
    parser.add_argument("--model", choices=["mlp", "cnn", "cnn_font", "both"], default="both",
                        help="which classifier(s) to train. 'both' trains the MLP "
                             "baseline, the CNN, and the CNN (Plate Font) specialist.")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--plates", type=int, default=200,
                        help="plates per condition")
    parser.add_argument("--target", type=int, default=None,
                        help="cap each class to this many samples when balancing real EMNIST "
                             "(default: median). Lower it, e.g. 4000, to train faster.")
    args = parser.parse_args()

    # Fail fast with clear guidance if --skip-download was given but the EMNIST
    # archives are not actually in data/raw.
    if args.skip_download and not args.fonts_only:
        raw = ROOT / "data" / "raw"
        needed = [
            "emnist-byclass-train-images-idx3-ubyte.gz",
            "emnist-byclass-train-labels-idx1-ubyte.gz",
            "emnist-byclass-test-images-idx3-ubyte.gz",
            "emnist-byclass-test-labels-idx1-ubyte.gz",
        ]
        if [n for n in needed if not (raw / n).exists()]:
            raise SystemExit(
                "The EMNIST archives are not in data/raw, so --skip-download cannot work.\n"
                "Do one of:\n"
                "  - run without --skip-download to fetch them (~550 MB), or\n"
                "  - drop the four emnist-byclass-*.gz files into data/raw, or\n"
                "  - train just the font model, which needs no EMNIST:\n"
                "      python -m src.emnist_loader --font-model\n"
                "      python -m src.train --model cnn_font"
            )

    started = time.time()

    run("Generating plate images with known text",
        ["-m", "src.generate_plates", "--per-condition", str(args.plates)])

    if args.fonts_only:
        run("Building the character set from rendered fonts",
            ["-m", "src.emnist_loader", "--fonts-only", "--per-class", "500"])
    else:
        if not args.skip_download:
            run("Downloading EMNIST ByClass", ["-m", "src.emnist_loader", "--download"])
        build_cmd = ["-m", "src.emnist_loader", "--build"]
        if args.target:
            build_cmd += ["--target", str(args.target)]
        run("Building the 36-class character set", build_cmd)

    models = ["mlp", "cnn", "cnn_font"] if args.model == "both" else [args.model]

    # The plate-font specialist needs its own font-heavy dataset. Build it right
    # before training so it is auto-trained alongside the others.
    if "cnn_font" in models:
        run("Building the printed-font dataset (chars_font.npz)",
            ["-m", "src.emnist_loader", "--font-model"])

    # Train every requested model, then score every one. The MLP is a quick
    # baseline, the CNN is the one we ship, and cnn_font is the printed-font
    # specialist for real plate lettering.
    for name in models:
        run(f"Training the {name}",
            ["-m", "src.train", "--model", name, "--epochs", str(args.epochs)])
    for name in models:
        run(f"Scoring the {name}", ["-m", "src.evaluate", "--model", name])

    # The trust cutoff uses whichever model was scored last (the CNN when both
    # ran), since that is the reader we recommend.
    run("Working out the trust cutoff", ["-m", "src.decide"])

    print("\n" + "=" * 70)
    print(f"  Setup finished in {(time.time() - started) / 60:.1f} minutes")
    print("=" * 70)
    print("\n  Upload screen:  streamlit run src/app.py")
    print("  Live webcam:    python -m src.webcam")
    print("  Results:        results/\n")


if __name__ == "__main__":
    main()
