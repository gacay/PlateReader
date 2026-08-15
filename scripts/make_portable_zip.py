"""
Make a portable zip of the project you can carry across machines.

By default it keeps the trained weights and the webcam captures, so the reader
works immediately on the next machine and your evidence travels with it. The only
things left out are the big, regenerable inputs: the EMNIST archives, the
generated plates, the processed tensors, and the cached fonts. Whoever unzips it
runs the data-build steps in docs/00_getting_started.md (weights are already
there, so no retraining needed unless they want to).

Use --with-dataset to also carry the built character set (data/processed) and the
generated plates (data/plates). That lets a teammate reproduce your training and
re-run the evaluation on identical data without downloading EMNIST at all, which
is what makes their check a real validation.

Use --minimal for a lean code-and-docs share that also drops the weights and
captures (the person trains their own).

Cross-platform: pure standard library, so it runs the same on macOS and Windows.

Run:
    python scripts/make_portable_zip.py                  # keeps weights + captures
    python scripts/make_portable_zip.py --with-dataset   # + processed datasets and plates (team validation)
    python scripts/make_portable_zip.py --minimal        # code and docs only
    python scripts/make_portable_zip.py --out C:\\Users\\me\\Desktop\\plate-reader.zip
"""

import argparse
import fnmatch
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Big, regenerable inputs. Their CONTENTS are always dropped; the folder itself is
# kept via its .gitkeep so a clean unzip still has somewhere to write.
SKIP_DIR_CONTENTS = ["data/raw", "data/plates", "data/processed", "data/fonts"]

# Junk that never belongs in a share (matched against forward-slash paths).
SKIP_GLOBS = [
    "*__pycache__/*", "*.pyc", "*.pyo",
    ".venv/*", "venv/*", ".git/*", ".pytest_cache/*",
    "*.egg-info/*", "*.ipynb_checkpoints/*", ".vscode/*", ".idea/*",
    "*.DS_Store", "Thumbs.db",
]

# Dropped only in --minimal mode. By default these are kept so the setup travels.
MINIMAL_SKIP_DIR_CONTENTS = ["results/captures"]
MINIMAL_SKIP_GLOBS = ["models/*.pt"]


def keep(rel: str, skip_dirs, skip_globs) -> bool:
    """Decide whether a repo-relative path belongs in the zip."""
    posix = rel.replace("\\", "/")
    if any(fnmatch.fnmatch(posix, pattern) for pattern in skip_globs):
        return False
    for folder in skip_dirs:
        if posix.startswith(folder + "/") and not posix.endswith("/.gitkeep"):
            return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Zip the project for carrying across machines.")
    parser.add_argument("--out", default=str(ROOT.parent / "plate-reader_portable.zip"),
                        help="where to write the zip (default: next to the repo folder)")
    parser.add_argument("--with-dataset", action="store_true",
                        help="also include the built character set (data/processed) and "
                             "the generated plates (data/plates) for exact reproduction")
    parser.add_argument("--minimal", action="store_true",
                        help="code and docs only; also drop weights and captures")
    args = parser.parse_args()
    out = Path(args.out).expanduser()

    skip_dirs = list(SKIP_DIR_CONTENTS)
    skip_globs = list(SKIP_GLOBS)
    if args.with_dataset:
        for folder in ("data/processed", "data/plates"):
            if folder in skip_dirs:
                skip_dirs.remove(folder)
    if args.minimal:
        skip_dirs += MINIMAL_SKIP_DIR_CONTENTS
        skip_globs += MINIMAL_SKIP_GLOBS

    files, total = 0, 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for path in sorted(ROOT.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(ROOT).as_posix()
            if not keep(rel, skip_dirs, skip_globs):
                continue
            # Nest everything under the repo folder name so it unzips tidily.
            z.write(path, arcname=f"{ROOT.name}/{rel}")
            files += 1
            total += path.stat().st_size

    size = out.stat().st_size
    print(f"Wrote {out}")
    print(f"{files} files, {total / 1e6:.1f} MB of content, {size / 1e6:.2f} MB zipped")
    if args.minimal:
        print("Minimal share: code and docs only. Excluded the EMNIST archives, "
              "generated plates, processed tensors, cached fonts, weights, and captures.")
    elif args.with_dataset:
        print("Team-validation bundle: kept weights, captures, the built character "
              "sets (chars_emnist.npz, chars_plate_font.npz), and the generated plates, so training and evaluation "
              "reproduce exactly. Excluded only the EMNIST archives and cached fonts "
              "(both regenerable / re-downloadable).")
    else:
        print("Kept the trained weights and webcam captures so the setup travels. "
              "Excluded only the EMNIST archives, generated plates, processed "
              "tensors, and cached fonts (all regenerable).")


if __name__ == "__main__":
    main()
