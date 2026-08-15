# 00 · Getting started, and how to get the data

This is the file to read first. It gets you from a fresh clone to a working
demo, and it answers the question that trips everyone up: **how do I get the
"MNIST" files?**

## First, the naming thing: EMNIST, not MNIST

The project does **not** use MNIST. MNIST is handwritten digits only, 0 to 9.
Plates contain letters, so we need letters too. We use **EMNIST ByClass**
(Extended MNIST), which is the same idea extended to digits plus A to Z plus
a to z.

So when someone says "the MNIST files," what they actually need is the four
**EMNIST ByClass** files. There is no plain-MNIST download step in this repo.

## Which Python command? (macOS vs Windows)

Throughout these docs, commands are shown twice:

- **macOS / Linux** use `python3` and `pip3`.
- **Windows** use `python` and `pip`.

Run the line that matches your machine. (Tip: once the virtual environment
below is activated, plain `python` usually works on macOS too, but `python3` is
always safe.)

## Install

Python 3.10 or newer.

```
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
pip3 install -r requirements.txt

# Windows
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` uses lower bounds instead of exact pins because we run macOS,
Windows, and Linux, and an exact `torch` pin fails on at least one of them. If
`pip install torch` gives you trouble, read the notes at the bottom of
`requirements.txt`. The common ones:

- **CPU-only machine:** `pip install torch --index-url https://download.pytorch.org/whl/cpu`
- **Apple silicon:** plain `pip install torch` is correct; the code finds the
  MPS device on its own.
- **Headless server (no camera):** swap `opencv-python` for
  `opencv-python-headless`.

## Getting the EMNIST data (the #1 question)

### The easy way

From the repo root:

```
# macOS / Linux
python3 -m src.emnist_loader --download

# Windows
python -m src.emnist_loader --download
```

That single command does all of this:

1. Downloads a ~550 MB zip from NIST
   (`https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip`).
2. Opens the zip and pulls out only the four files we need.
3. Writes them into `data/raw/`.
4. Prints the size and a short checksum of each file so you can see they arrived
   whole.

The four files it extracts:

```
emnist-byclass-train-images-idx3-ubyte.gz
emnist-byclass-train-labels-idx1-ubyte.gz
emnist-byclass-test-images-idx3-ubyte.gz
emnist-byclass-test-labels-idx1-ubyte.gz
```

These live in `data/raw/` and are **never committed to Git** (see `.gitignore`).
That is on purpose: they are large and public, so a fresh clone always starts
with an empty `data/raw/` and each person downloads their own copy. If you clone
the repo and `data/raw/` looks empty, that is expected, not a bug.

### If the download fails

That NIST link is slow and occasionally down. If the command fails, it prints
exactly what to do: download the zip by hand from the same URL in a browser,
then drop the four `.gz` files directly into `data/raw/`. After that, skip the
download and go straight to the build step below.

You do **not** need to unzip the four files. The loader reads them gzipped.

Once the files are in `data/raw/`, you can confirm they are readable with:

```
# macOS / Linux
python3 -c "from src.emnist_loader import verify_files; verify_files()"

# Windows
python -c "from src.emnist_loader import verify_files; verify_files()"
```

That prints the size and checksum of each file, or tells you which one is
missing.

### You don't have to wait 550 MB to start working

The plate-font models need no EMNIST at all, so you can build their data and
train them while the archive downloads:

```
# macOS / Linux
python3 -m src.emnist_loader --plate --per-class 300
python3 -m src.train --model cnn_plate_font --epochs 6

# Windows
python -m src.emnist_loader --plate --per-class 300
python -m src.train --model cnn_plate_font --epochs 6
```

This renders characters in the plate font and trains on them. It gives you a
working reader end to end, and `cnn_plate_font` is the model we recommend anyway.
The EMNIST models are what you add once the download finishes, so the results
table can compare handwriting against plate letters. See
[02_character_data.md](02_character_data.md) for why the two sets are separate.

## The full rebuild, in order

Once EMNIST is in `data/raw/`, four commands take you from nothing to a trained,
scored model:

```
# macOS / Linux
python3 -m src.emnist_loader --download      # get the data (skip if already done)
python3 -m src.generate_plates               # draw our own test plates
python3 -m src.emnist_loader --plate         # chars_plate_font.npz, plate letters
python3 -m src.train --model cnn_plate_font  # models/cnn_plate_font.pt

# Windows (same commands, use python)
python -m src.emnist_loader --download
python -m src.generate_plates
python -m src.emnist_loader --plate
python -m src.train --model cnn_plate_font
```

Or run all of it, plus scoring, with one command:

```
# macOS / Linux
python3 scripts/setup_all.py

# Windows
python scripts/setup_all.py
```

Useful flags on that script:

- `--skip-download` if the EMNIST files are already in `data/raw/`.
- `--plate-only` trains just the two plate-font models. It needs no EMNIST, so
  it is the fast way to get a working reader while the download runs.
- `--target 4000` caps each class when balancing EMNIST, so training stays to a
  few minutes instead of tens of minutes.
- `--epochs`, `--plates`, and `--per-class` tune training length, the number of
  test plates per condition, and the plate-font samples per class.

It stops on the first failure and prints what broke, so a bad step is obvious
instead of quietly producing an empty dataset.

## Make a portable copy

To move the project to another machine:

```
# macOS / Linux
python3 scripts/make_portable_zip.py

# Windows
python scripts/make_portable_zip.py
```

That writes `plate-reader_portable.zip` next to the repo folder. By default it
**keeps the trained weights and the webcam captures**, so the reader works on the
next machine without retraining and your evidence travels with it. It leaves out
only the big, regenerable inputs: the EMNIST archives, generated plates, processed
tensors, and cached fonts. After unzipping, run the data-build steps above (the
weights are already there).

For a lean code-and-docs share for a teammate who will train their own model, add
`--minimal`, which also drops the weights and captures:

```
python3 scripts/make_portable_zip.py --minimal
```

## Comparing runs across machines

Every training run appends one line to `results/train_history.jsonl`, recording
the accuracy, the time, and the machine (OS, CPU, device). To compare the same
model on, say, your Mac and your Windows laptop, copy each machine's
`train_history.jsonl` into one `results/` folder (rename them so they don't
clash) and run:

```
# macOS / Linux
python3 scripts/merge_logs.py

# Windows
python scripts/merge_logs.py
```

It writes `results/model_comparison_all_machines.csv`, one row per run, so a 150s
run on Apple silicon and a 320s run on a Windows CPU sit side by side.

## Run the demo

```
# macOS / Linux
streamlit run src/app.py       # upload screen
python3 -m src.webcam          # live camera

# Windows
streamlit run src/app.py
python -m src.webcam
```

Both need trained weights in `models/`. If you just cloned, do the rebuild
above first. Details in [09_webcam_and_app.md](09_webcam_and_app.md).

## Check everything works

```
# macOS / Linux
python3 -m pytest tests/ -v

# Windows
python -m pytest tests/ -v
```

The one that matters most is `test_storage_roundtrip_loses_nothing`. If it
fails, stop and fix it before trusting any accuracy number. Details in
[11_tests.md](11_tests.md).

## What lives where

```
data/raw/         EMNIST archives, downloaded, not committed  <- the #1 question
data/plates/      generated test plates, one folder per condition
data/processed/   chars_emnist.npz, written by the build step
data/fonts/       cached rendered characters
models/           trained weights (.pt)
results/          metrics, charts, confusion matrix, webcam captures
src/              the pipeline, one file per stage
tests/            the guards
notebooks/        exploration only, they import from src, never define pipeline code
```

## Demo questions this file helps with

- "Show me the setup. How does a grader run this from a clean clone?" → the full
  rebuild section, or just `python scripts/setup_all.py`.
- "Where does the training data come from?" → EMNIST ByClass, plus rendered
  fonts to close the handwriting-to-print gap.
