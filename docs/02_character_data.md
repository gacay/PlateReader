# 02 · Stage 2: build the character training data

**Code:** `src/emnist_loader.py` and `src/fonts_dataset.py` · **Owner:** Joel

This is your stage, Joel. It turns the raw EMNIST archives (plus rendered fonts)
into a clean 36-class dataset the model can train on.

## What it does

Reads the four raw EMNIST ByClass files, fixes three things about them that
would otherwise cost a day, mixes in printed-font characters, evens out the
class counts, splits into train/validation/test, and writes one file:
`data/processed/chars_emnist.npz`.

## The 36 classes

Plates use digits `0-9` and capital letters `A-Z`. That is 36 classes. Their
order in the string `CLASSES` (in `config.py`) **is** the label the model
predicts: index 0 is `0`, index 10 is `A`, index 35 is `Z`.

EMNIST ByClass actually has 62 classes: digits, then uppercase, then lowercase.
We fold each lowercase letter into its capital, because a lowercase `a` is still
an `A` on a plate, and folding gives the rare letters more samples.

## Where EMNIST comes from

Covered in full in [00_getting_started.md](00_getting_started.md). Short version:
`python -m src.emnist_loader --download` fetches and extracts the four files
into `data/raw/`; they are never committed to Git.

## The three things about EMNIST that will cost you a day

All three are handled in this file. This is the part to understand well, because
it is exactly what the demo will probe.

### 1. The images are stored sideways

EMNIST stores each character rotated 90° and mirrored compared to MNIST. If your
characters look sideways, this is why.

- **Fix:** `load_images` transposes the last two axes to put them upright.
- **Guard:** `assert_orientation` proves the fix is still there. It uses the
  fact that a digit `1` has almost all its ink in the middle **columns**. If the
  images were still sideways, that ink would sit in the middle **rows** instead.
  The check compares the two and raises if the picture is on its side. So if
  someone deletes the transpose, or applies it twice, the build fails loudly
  instead of training a model on sideways characters.

### 2. The classes are wildly uneven

ByClass keeps the natural frequency of English text, so there is plenty of `E`
and almost no `Q`. Plate characters are close to uniform, so a model that has
seen 40,000 `E` and 900 `Q` will guess `E` far too often.

- **Fix:** `balance_classes` caps the common classes and repeats the rare ones.
  The target count defaults to the median, which trims the giants without
  inventing too many copies of the rare classes.
- **Alternative:** if balancing hurts accuracy, the plan is to switch to class
  weights in the loss instead. Either way, write down what you chose.

### 3. EMNIST is handwriting; plates are printed

A model trained only on handwriting does worse on printed plate type. This is
**Spike A** in the kickoff document. Instead of mixing the two, we build two
separate sets: `--emnist` writes the handwriting-only set, and `--plate` writes
a set rendered by `fonts_dataset.py` in the real plate font. Training one pair
of models on each set measures the gap rather than papering over it.

## The build step

`build(...)` is the one command that assembles the dataset. In order it:

1. Verifies the four raw files are present.
2. Loads and concatenates the EMNIST train and test images (we re-split
   ourselves, so we don't rely on their split).
3. Runs `assert_orientation` (the guard from problem 1).
4. Filters to the 36 plate classes and relabels them 0–35, folding lowercase.
5. Prints the rarest classes, so you can see the imbalance before fixing it.
6. Mixes in the rendered-font characters (problem 3).
7. Balances the classes (problem 2).
8. Splits into train/validation/test with a fixed seed.
9. Writes `data/processed/chars_emnist.npz`.

```
# macOS / Linux
python3 -m src.emnist_loader --download        # get the raw files
python3 -m src.emnist_loader --emnist           # assemble chars_emnist.npz

# Windows
python -m src.emnist_loader --download
python -m src.emnist_loader --emnist
```

Flags on `--emnist`:

- `--no-fonts` skip the printed characters (to measure the handwriting gap).
- `--no-balance` skip class balancing.
- `--drop-lowercase` drop lowercase instead of folding into capitals.
- `--plate` skip EMNIST entirely and build from rendered fonts (for testing
  before the download finishes).
- `--per-class N` rendered samples per class when fonts are used.
- `--target N` cap/floor each of the 36 classes to N samples when balancing
  (default: the median). Lower it, e.g. `--target 4000`, to keep training on
  real EMNIST to a few minutes.

`load_processed()` reads `chars_emnist.npz` back for the training script and raises a
clear error if it's missing.

## The fonts half: `fonts_dataset.py`

EMNIST is handwriting, plates are printed, so we render printed characters. These
become the `chars_plate_font.npz` set the plate-font models train on; they are
not mixed into the EMNIST set.

- **`available_fonts()`** returns the real plate typeface
  (`assets/fonts/LicensePlateUSA.ttf`), and nothing else. Generic fonts were
  removed so the plate models learn the font they actually have to read.
- **`render_char(...)`** draws one character white-on-black with a small random
  wobble: a few pixels of shift, a small rotation, sometimes a blur, sometimes
  noise. The wobble matters. Without it, every sample of a class in a font is
  pixel-identical and the model memorizes 36 pictures instead of learning 36
  shapes.
- **`build(per_class, seed)`** renders `per_class` samples for each of the 36
  classes. Every rendered character goes through `normalize_char`, the exact
  same stage-5 function the live camera uses, so the samples are already in the
  model's format.
- **`load_or_build(...)`** caches the render in `data/fonts/` so you only pay the
  cost once.

## Gotchas

- **`chars_emnist.npz` is derived, not source.** If you change the class list, the
  balancing, or the fonts, rebuild it. Training reads only this file.
- **The orientation guard needs enough `1` samples** to work; on tiny synthetic
  sets it silently skips (this is intentional and covered by a test).
- **Fonts-only is for plumbing, not results.** Always retrain on EMNIST before
  reporting a number.

## Feeds into

`data/processed/chars_emnist.npz` → `train.py` (stage 6). The 36-class label order is
shared through `config.py`, so inference decodes predictions the same way.

## Demo questions this answers

- "What are your train, validation, and test sizes, and how are the classes
  spread?" → printed by `build`; balancing makes the classes near-uniform.
- "EMNIST is handwriting. How do you read printed plates?" → we mix in rendered
  printed fonts; Spike A measured how big the gap was.
