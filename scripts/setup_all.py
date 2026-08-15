"""
Run the whole setup in one go.

    python scripts/setup_all.py                  # download EMNIST, build both sets, train all 4
    python scripts/setup_all.py --skip-download  # EMNIST already in data/raw
    python scripts/setup_all.py --plate-only     # only the plate-font models, no EMNIST needed

This is what a grader runs after cloning. Each step prints what it is doing and
stops on the first failure, so a broken step is obvious instead of silently
producing an empty dataset.

It trains all four models so the results table can compare them:

    mlp_emnist       cnn_emnist        <- trained on EMNIST handwriting
    mlp_plate_font   cnn_plate_font    <- trained on the real plate font

The two "emnist" models need the EMNIST archives; the two "plate_font" models do
not, which is what --plate-only is for.
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# The four models, and which need EMNIST. Kept in one place so adding a model is
# a one-line change here and in src/model.py.
EMNIST_MODELS = ["mlp_emnist", "cnn_emnist"]
PLATE_MODELS = ["mlp_plate_font", "cnn_plate_font"]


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


def require_emnist() -> None:
    """Stop early with clear guidance if the EMNIST archives are not in data/raw."""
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
            "  - train only the plate-font models, which need no EMNIST:\n"
            "      python scripts/setup_all.py --plate-only"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the data and train all four models.")
    parser.add_argument("--skip-download", action="store_true",
                        help="EMNIST files are already in data/raw")
    parser.add_argument("--plate-only", action="store_true",
                        help="train only the plate-font models (no EMNIST needed)")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--plates", type=int, default=200, help="plates per condition")
    parser.add_argument("--per-class", type=int, default=900,
                        help="rendered samples per class for the plate-font set")
    parser.add_argument("--target", type=int, default=None,
                        help="cap each class to this many samples when balancing EMNIST "
                             "(default: median). Lower it, e.g. 4000, to train faster.")
    args = parser.parse_args()

    models = list(PLATE_MODELS)
    if not args.plate_only:
        require_emnist() if args.skip_download else None
        models = EMNIST_MODELS + PLATE_MODELS

    started = time.time()

    # 1. Evaluation plates, drawn in the real plate font.
    run("Generating plate images with known text",
        ["-m", "src.generate_plates", "--per-condition", str(args.plates)])

    # 2. Training sets. Build only what the requested models need.
    if not args.plate_only:
        if not args.skip_download:
            run("Downloading EMNIST ByClass", ["-m", "src.emnist_loader", "--download"])
        emnist_cmd = ["-m", "src.emnist_loader", "--emnist"]
        if args.target:
            emnist_cmd += ["--target", str(args.target)]
        run("Building the EMNIST handwriting set (chars_emnist.npz)", emnist_cmd)

    run("Building the plate-font set (chars_plate_font.npz)",
        ["-m", "src.emnist_loader", "--plate", "--per-class", str(args.per_class)])

    # 3. Train every model, then score every model. The plate-font CNN is scored
    #    last so the trust cutoff in step 5 uses the reader we actually recommend.
    for name in models:
        run(f"Training {name}",
            ["-m", "src.train", "--model", name, "--epochs", str(args.epochs)])
    for name in models:
        run(f"Scoring {name}", ["-m", "src.evaluate", "--model", name])

    # 4. Merge the per-run logs into one comparison table across machines/models.
    run("Merging training logs", ["scripts/merge_logs.py"])

    # 5. The trust cutoff and the yearly cost, using the last-scored model.
    run("Working out the trust cutoff", ["-m", "src.decide"])

    print("\n" + "=" * 70)
    print(f"  Setup finished in {(time.time() - started) / 60:.1f} minutes")
    print("=" * 70)
    print("\n  Models trained:  " + ", ".join(models))
    print("  Upload screen:   streamlit run src/app.py")
    print("  Live webcam:     python -m src.webcam")
    print("  Results:         results/\n")


if __name__ == "__main__":
    main()
