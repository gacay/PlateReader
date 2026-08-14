# 06 · Stage 7: join and score

**Code:** `src/infer.py` · **Owner:** Haro

## What it does

The single reading path for the whole project. Give it a plate picture, get back
the plate text, a confidence for every character, and the crops. Both the upload
screen and the webcam call this exact function, so there is only one way a plate
gets read.

```
picture in  ->  read_plate()  ->  PlateRead(text, confidences, boxes, crops, ...)
```

## Why it matters

Having one reading path means the demo, the webcam, and the scoring script can
never disagree about what a picture says. It also means the confidence rule (see
below) is defined once.

## The `PlateRead` object

Everything one read produced. The screens render it directly. Key properties:

- **`plate_confidence`** — the **lowest** character confidence on the plate, not
  the average. One weak character is enough to send the wrong bill, and an
  average would hide it behind five strong ones. This is the number the billing
  decision uses.
- **`mean_confidence`** — the average, kept because it's useful for error
  analysis and for the webcam vote.
- **`flagged`** — positions whose confidence is below `LOW_CONFIDENCE` (0.60).
- **`display()`** — the plate text with weak characters wrapped in brackets, so
  low-confidence characters are marked in the output instead of hidden.
- **`used_fallback`** — whether stage 4 had to resort to equal-column splitting.

## How to run it

```
# macOS / Linux
python3 -m src.infer data/plates/clean/clean_0000.png
python3 -m src.infer some_plate.jpg --model mlp --expected 6

# Windows
python -m src.infer data/plates/clean/clean_0000.png
python -m src.infer some_plate.jpg --model mlp --expected 6
```

- `--model` which weights to use (`cnn` or `mlp`).
- `--expected` the expected character count, which turns on stage 4's fallback
  split if the blob count doesn't match.
- `--robust` uses the real-world binarization profile (adaptive threshold + glare
  suppression) for photos with uneven light, glare, or gradient/coloured
  backgrounds. Off by default; the webcam turns it on for live captures.
- `--locate` finds the plate rectangle inside the image and reads only there,
  for pictures with clutter (fingers, background) around the plate. Off by
  default; the webcam turns it on.

It prints the read, the character count, plate confidence (lowest), mean
confidence, a note if the fallback was used, and a per-character breakdown with
low-confidence characters marked.

## The key functions

- **`load_model(name, device)`** loads trained weights **once** and caches them
  in memory. The webcam calls this every frame; reading a file from disk 30
  times a second would make the demo crawl.
- **`classify_crops(crops, model_name)`** runs the crops through
  `batch_normalize` (the shared stage-5 function) and then the model. It
  exponentiates the `log_softmax` output back into plain probabilities, takes
  the top one per character as the prediction, and its probability as the
  confidence.
- **`read_plate(image, model_name, expected)`** the top-level call. Accepts a
  file path, a grayscale array, or a colour array, so the upload screen and
  webcam can hand it whatever they already have. It runs stages 3–4 (segment),
  then stage 5+6 (normalize + classify), and packages the result.

## Gotchas

- **Confidence is the minimum, on purpose.** If someone "fixes" it to use the
  mean, the billing math gets more optimistic and wrong bills go up. Leave it.
- **No weights, clear error.** If `models/<model>.pt` is missing, it tells you to
  train first rather than failing cryptically.
- **Confidence is not accuracy.** A confident wrong read is still wrong; that's
  why stage 8 and the cost curve exist, and why we look at accuracy *within*
  confidence bands in evaluation.

## Feeds into

The `PlateRead` goes to `decide.py` (stage 8) for the billing rule, to the
screens for display, and to `evaluate.py` for scoring.

## Demo questions this answers

- "How confident is the reader, and what does that number mean?" → per-character
  probability from the softmax; plate confidence is the weakest character.
- "What happens when one character is unclear?" → it's marked in brackets and
  drags the plate confidence down, which can send the whole plate to review.
