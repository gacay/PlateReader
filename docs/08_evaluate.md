# 08 · Measure: the scoring script

**Code:** `src/evaluate.py` · **Owner:** King

## What it does

Reads every generated plate, runs the full pipeline on it, and tallies the
results into the numbers the report quotes. It writes accuracy per condition, a
confusion matrix, and `reads.json` (which `decide.py` needs for the cost curve).

## Why it matters

Every number in the write-up comes out of here, and every number carries the
condition it was measured under. A number without its conditions costs marks and
can't be reproduced.

## How to run it

```
# macOS / Linux
python3 -m src.evaluate
python3 -m src.evaluate --model mlp --condition clean
python3 -m src.evaluate --limit 50        # quick smoke test

# Windows
python -m src.evaluate
python -m src.evaluate --model mlp --condition clean
python -m src.evaluate --limit 50
```

- `--model` which weights to score (`cnn` or `mlp`).
- `--condition` score only one condition (`clean`, `blurred`, `noisy`, `tilted`,
  `dim`).
- `--limit` score only the first N plates, for a fast check.

## The one rule that shapes everything: two kinds of error

Character accuracy is computed **only on plates where the cutting step produced
the right number of crops.** Mixing cutting mistakes into character accuracy
would let a cutting bug masquerade as a model problem, and we'd waste days
retraining a model that was fine.

So three separate numbers per condition:

- **Cutting success rate** — plates where the crop count matched the truth,
  over all plates. Reported on its own.
- **Character accuracy** — correct characters over total, counted only on
  correctly-cut plates.
- **Plate accuracy** — plates where every character is right, over all plates.

Plate accuracy is always far below character accuracy, because a 6-character
plate needs 6 correct reads in a row. At 90% per character that's `0.9^6 ≈ 53%`.
That arithmetic goes in the summary so nobody reads the drop as a bug.

## The key functions

- **`load_manifest(condition)`** reads the `labels.csv` the generator wrote.
- **`score(model, condition, limit)`** loops every plate, calls `read_plate`,
  and tallies per-condition stats, the 36×36 confusion matrix, and the
  `reads_for_cost` list (each read's truth, prediction, correctness, and
  confidence).
- **`summarise(...)`** turns the tallies into the printed table, plus an `ALL`
  row.
- **`top_confusions(...)`** the character pairs mixed up most often.
- **`save_confusion_chart(...)`** draws the matrix with matplotlib's `Agg`
  backend, so it works on a headless machine (saved, not shown).

## What it writes to `results/`

| File | What it holds |
|---|---|
| `accuracy_by_condition_<model>.csv` | the per-condition table |
| `reads.json` | every read with truth, confidence, correct flag |
| `confusion_<model>.npy` | the raw 36×36 matrix |
| `confusion_<model>.png` | the matrix as a chart |
| `run_info.json` | model, date, git commit, and headline accuracy for this scoring run |

`reads.json` is the input to `decide.py`, so run `evaluate` before `decide`.

## Expected failure modes to name in the write-up

Look-alike pairs (`0`/`O`, `1`/`I`, `8`/`B`, `5`/`S`, `2`/`Z`), characters that
touch and get cut as one blob, thin characters (`1`, `I`) that fail the blob
size filter, tilted plates where boxes overlap, and the handwriting-to-print
gap. The confusion matrix surfaces the first group; the cutting success rate
surfaces the rest.

## Gotchas

- **Run the generator first.** No `labels.csv`, no scoring.
- **Confusion is filled only from correctly-cut plates**, matching the accuracy
  rule above.
- **Headless is handled**, so this runs on a server with no display.

## Demo questions this answers

- "What's your accuracy, under what conditions?" → the per-condition table, not
  one blended number.
- "Which characters does the model mix up?" → the confusion matrix and the
  top-confusions list.
