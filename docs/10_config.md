# 10 · Settings: `config.py`

**Code:** `src/config.py` · **Owner:** Joel (shared by everyone)

## What it is

A single place for every number and path the pipeline shares. Nothing here is
computed at import time beyond making the data folders. The point is that
training and inference read the same constants, so they cannot drift apart.

If you're about to hard-code a number in a stage file, check whether it belongs
here instead.

## The groups

### Paths

`ROOT`, `DATA`, `RAW`, `PLATES`, `PROCESSED`, `FONT_CHARS`, `MODELS`,
`RESULTS`. Everything is relative to the repo root (`ROOT`), so the code runs
from a clean clone no matter where the repo sits on disk. The folders are
created automatically on import, so a fresh clone doesn't error on a missing
`data/` directory.

### The 36 classes

```python
CLASSES = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
```

The **index position in this string is the class label the model predicts.**
Index 0 is `0`, index 10 is `A`, index 35 is `Z`. `CLASS_TO_IDX` and
`IDX_TO_CLASS` are built from it. Change this and you change what every label
means, so you'd have to rebuild the dataset and retrain.

### Image geometry — the training/inference contract

```python
IMG_SIZE = 28    # final square handed to the model
INK_BOX = 20     # character scaled to fit inside this, then centered
PIXEL_MEAN = 0.5
PIXEL_STD = 0.5
```

These three ideas are applied only in `normalize.py`, and `train.py` uses the
same `PIXEL_MEAN`/`PIXEL_STD` so the two paths match. **Change `IMG_SIZE` or
`INK_BOX` and you must retrain**, because the saved weights assume them.

### Plate generation

`PLATE_W`, `PLATE_H`, `PLATE_FONT_SIZE`, `PLATE_CHAR_GAP`,
`PLATES_PER_CONDITION`, `CONDITIONS`, and `PLATE_LAYOUT` (`"LLLDDD"`, where `L`
is a letter and `D` a digit). `PLATE_CHAR_GAP` is the one to be careful with:
too small and characters touch, breaking the cutting step.

### Training

`SEED = 42`, `BATCH_SIZE = 64`, `LEARNING_RATE = 0.001`, `EPOCHS = 8`,
`VAL_FRACTION = 0.1`, `TEST_FRACTION = 0.1`. The seed feeds every random source
so runs are reproducible.

### Inference and the business rule

```python
LOW_CONFIDENCE = 0.60   # characters below this are flagged (bracketed) in output
TRUST_CUTOFF   = 0.85   # plates below this go to a human (default, decide.py sweeps it)
```

Cost inputs:

```python
VEHICLES_PER_DAY = 4_200
READS_PER_YEAR   = 4_200 * 365      # 1,533,000
COST_WRONG_BILL  = 8.50             # case brief
COST_HUMAN_REVIEW = 0.09            # OUR assumption, not a client figure
```

The $0.09 is our own estimate (15 seconds at $22/hour loaded). The business note
must say so.

## Gotchas

- **This is the drift-prevention file.** The reason training and inference agree
  is that they both import these constants instead of each keeping their own.
- **Editing geometry means retraining.** There's no version check on weights, so
  a mismatch shows up as silently bad accuracy, not an error.
