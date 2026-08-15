# Meridian plate reader

Team HJHJ · ISM 6642 · Machine Learning for Business Applications

Reads letters and digits from a cropped vehicle plate image, from a file or
from a live webcam, and says whether the read is good enough to bill
automatically.

Members: Joel, Javier, Haro, Victoria, King

---

## Run the demo

```
streamlit run src/app.py
```

Live webcam:

```
python -m src.webcam
```

Both need trained weights in `models/`. If you have just cloned the repository,
follow Setup below first.

---

## Setup

Python 3.10 or newer.

```
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Then build the data and train. The one command that does everything (download,
both datasets, all four models, scoring, log merge) is:

```
python scripts/setup_all.py
```

If the EMNIST archives are already in `data/raw`, skip the download:

```
python scripts/setup_all.py --skip-download
```

Or run the steps by hand:

```
python -m src.emnist_loader --download      # 550 MB, a few minutes
python -m src.generate_plates               # our own plates with known text
python -m src.emnist_loader --emnist        # chars_emnist.npz, handwriting
python -m src.emnist_loader --plate         # chars_plate_font.npz, plate letters
python -m src.train --model cnn_plate_font  # models/cnn_plate_font.pt
```

### While the download runs

The plate-font models need no EMNIST, so you can build their data and train them
while the 550 MB archive is still coming down:

```
python scripts/setup_all.py --plate-only
```

---

## Measure

```
python -m src.evaluate            # accuracy by condition, confusion matrix
python -m src.decide              # the trust cutoff and the yearly cost
```

`evaluate` writes to `results/`:

| File | What it holds |
|---|---|
| `accuracy_by_condition_cnn.csv` | character accuracy, plate accuracy, cutting success, per condition |
| `reads.json` | every read with its truth, its confidence, and whether it was right |
| `confusion_cnn.png` | the 36 by 36 confusion matrix |
| `model_comparison.csv` | every model trained, side by side |
| `cost_by_cutoff.csv` | yearly cost at each trust cutoff |
| `recommended_cutoff.json` | the cutoff with the lowest cost |

Every number states the condition it was measured under. A number without its
conditions is not usable in the report.

---

## Tests

```
python -m pytest tests/ -v
```

The most important one is `test_storage_roundtrip_loses_nothing`. Training
images and live camera crops must go through the same sizing function, or the
model scores well in validation and falls apart on real pictures. If that test
fails, stop and fix it before trusting any accuracy number.

---

## How it works

Eight stages. Each takes one thing and hands the next stage another thing.

| # | Stage | File | In | Out |
|---|---|---|---|---|
| 1 | Make plate images | `generate_plates.py` | text we choose | plate pictures plus true text |
| 2 | Build character data | `emnist_loader.py`, `fonts_dataset.py` | EMNIST handwriting, and plate-font letters | two 36-class datasets, one per training source |
| 3 | Threshold | `segment.py` | a plate picture | white characters on black |
| 4 | Cut | `segment.py` | the black and white plate | character boxes in reading order |
| 5 | Size and center | `normalize.py` | one character box | a 28 by 28 image in training format |
| 6 | Classify | `model.py`, `train.py` | a 28 by 28 image | a character and a confidence |
| 7 | Join | `infer.py` | all character predictions | plate text and a plate confidence |
| 8 | Decide | `decide.py` | plate text and confidence | bill it, or send it to a person |

The webcam wraps stages 3 through 8 in a frame loop and votes across the last
7 reads before it shows a settled answer.

### The 36 classes

Digits 0 to 9 and capital letters A to Z. Lowercase EMNIST samples are folded
into their capital, since a lowercase a is still an A on a plate and folding
gives the rare letters more samples.

### Three things about EMNIST

1. The images are stored transposed compared to MNIST. `load_images` fixes it
   and `assert_orientation` proves the fix is still there.
2. ByClass keeps the natural frequency of English text, so there is plenty of E
   and almost no Q. `balance_classes` caps the common ones and repeats the rare
   ones.
3. EMNIST is handwriting and plates are printed. Rather than mix the two, we
   keep them apart: `emnist_loader.py --emnist` builds a handwriting-only set and
   `--plate` builds a plate-font-only set, so we can train one pair of models on
   each and measure the gap. `fonts_dataset.py` renders the plate-font set.

---

## Models

Two networks times two training sets makes four models. Pick one with `--model`.
The name is always `{architecture}_{data}`.

| Name | Network | Trained on |
|---|---|---|
| `mlp_emnist` | 784 to 128 to 64 to 36 | EMNIST handwriting |
| `cnn_emnist` | 2 conv layers, pooling, 2 fully connected | EMNIST handwriting |
| `mlp_plate_font` | 784 to 128 to 64 to 36 | the real plate font |
| `cnn_plate_font` | 2 conv layers, pooling, 2 fully connected | the real plate font |

The `emnist` pair learns from handwritten characters, the `plate_font` pair from
characters set in the licence-plate typeface. Comparing the two columns is the
point: it shows how far handwriting carries you on printed plates, and how much
the real font buys you. `cnn_plate_font` is the reader we recommend and the
default everywhere.

Settings live in `src/config.py`: Adam at a learning rate of 0.001, batch size
64, 8 epochs, seed 42, negative log likelihood loss paired with log softmax.

Change `IMG_SIZE` or `INK_BOX` and you must retrain. The saved weights assume
them.

---

## The business rule

A wrong read is not a small mistake. It bills the wrong customer, which costs
Meridian about $8.50 in call center time.

`decide.py` sweeps the trust cutoff from 0.50 to 0.99 and reports the yearly
cost at each one. Raise the cutoff and fewer wrong bills go out but more reads
land on a person's desk. The lowest point on that curve is the recommendation.

Cost inputs are in `src/config.py`. The $0.09 human review cost is our own
assumption, 15 seconds at a $22 per hour loaded rate, not a client figure. Say
so in the business note.

---

## The rule about plate photos

Do not photograph plates on cars that are not yours. Plate numbers are personal
data under GDPR and under several state laws. A team submitting scraped or
secretly captured plate imagery gets a zero.

Everything here is either drawn by `generate_plates.py` or printed on a card by
us. The webcam mode only ever sees printed cards.

---

## Repository layout

```
plate-reader/
  README.md
  requirements.txt
  data/
    raw/            EMNIST archives, downloaded, not committed
    plates/         generated plates, 1 folder per condition
    processed/      chars_emnist.npz written by the build step
    fonts/          cached rendered characters
  models/           trained weights
  results/          metrics, charts, captures
  docs/             stage-by-stage explainers; presentationInfo/ holds the write-ups
  notebooks/        exploration and reports, they import from src
  scripts/
    setup_all.py          build data, train, score, decide, in one go
    merge_logs.py         merge training logs across machines
    make_portable_zip.py  zip the project to carry across machines (keeps weights + captures; --minimal for code only)
  src/              the pipeline
  tests/            the guards
```

New here? Start with `docs/README.md`, then `docs/00_getting_started.md`.

Notebooks import from `src`. They never define pipeline code. A function that
lives only in a notebook cannot be tested, cannot be imported by the webcam, and
will drift from its copy in the other notebook.

---

## Troubleshooting

**The characters look sideways.** The transpose in `load_images` was removed or
applied twice. `assert_orientation` should have caught it. Run the tests.

**The webcam will not open.** On macOS, allow camera access for your terminal in
System Settings, Privacy and Security, Camera. On Windows, close anything else
using the camera. Try `--camera 1` if you have more than one.

**Validation accuracy is high but real pictures fail.** Run
`python -m pytest tests/test_normalize.py`. This is almost always sizing drift
between the training path and the live path.

**The character count is wrong.** That is a cutting mistake, not a reading
mistake, and retraining will not fix it. Pass `--expected 6` to turn on the
equal-column fallback, and check the cutting success rate in `evaluate`.

**Nothing is found in a dark picture.** Stage 3 retries with an adaptive
threshold when an expected count is given. Try `--expected`.
