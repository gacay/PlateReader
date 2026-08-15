# 01 · Stage 1: make plate images

**Code:** `src/generate_plates.py` · **Owner:** King

## What it does

Draws our own license-plate pictures in code: black characters on a white
background, at a size and layout we choose. It then makes degraded copies under
five conditions and writes a `labels.csv` listing the true text of every plate.

Output lands in `data/plates/`, one folder per condition, plus the labels file:

```
data/plates/
  clean/    clean_0000.png ...
  blurred/  blurred_0000.png ...
  noisy/    noisy_0000.png ...
  tilted/   tilted_0000.png ...
  dim/      dim_0000.png ...
  labels.csv   condition, file, text
```

## Why it matters

Two reasons, one legal and one practical.

**Legal:** we are not allowed to photograph plates on cars that are not ours.
Plate numbers are personal data under GDPR and several state laws, and a team
that submits scraped or secretly captured plate imagery gets a zero. Drawing our
own plates sidesteps that entirely. See section 11 of the kickoff document.

**Practical:** because we pick the text, the correct answer arrives for free.
There is nothing to hand-label. And because we control the picture quality, we
can degrade a plate one specific way at a time and then report accuracy per
condition instead of one blurry average.

## How to run it

```
# macOS / Linux
python3 -m src.generate_plates
python3 -m src.generate_plates --per-condition 50 --layout LLLDDDD

# Windows
python -m src.generate_plates
python -m src.generate_plates --per-condition 50 --layout LLLDDDD
```

- `--per-condition` how many plates per condition (default 200, so 1,000 total).
- `--layout` the plate shape. `L` is a letter, `D` is a digit. `LLLDDD` is the
  standard 6-character plate; use a 7-character layout to stress the cutting
  step.
- `--seed` fixes the random text and degradation so two runs match.

## The five conditions

Each one isolates a single real-world problem so the results table can say which
one hurts us most:

| Condition | What it simulates | How |
|---|---|---|
| `clean` | ideal capture | no change |
| `blurred` | soft focus | Gaussian blur, radius 1.5 |
| `noisy` | grainy sensor | Gaussian noise, spread ~15 on 0–255 |
| `tilted` | card held at an angle | rotate between −8° and +8° |
| `dim` | poor lighting | brightness ×0.5, contrast ×0.6 |

## The key functions

- **`find_font(size)`** loads the real licence-plate typeface from
  `assets/fonts/LicensePlateUSA.ttf`. Every plate is drawn in it, so the test
  plates look like real plates. Generic fonts were removed on purpose.
- **`random_plate_text(layout, rng)`** builds one plate string from the layout.
- **`draw_plate(text, font)`** draws one clean plate. Characters are placed one
  at a time so we control the gap between them (`PLATE_CHAR_GAP`, 6 pixels). Too
  small a gap and characters touch, which breaks stage 4.
- **`apply_condition(img, condition, rng)`** degrades a clean plate one way.
- **`generate(...)`** writes every folder plus the `labels.csv`.

## Gotchas

- **Character gap is load-bearing.** If you shrink `PLATE_CHAR_GAP` in
  `config.py`, characters may touch and stage 4 will read two characters as one
  blob. That shows up as a cutting error, not a reading error.
- **Font must exist.** `find_font` raises a clear error if
  `assets/fonts/LicensePlateUSA.ttf` is missing. There is no fallback: the plate
  font is the point. See `assets/fonts/NOTICE.md` for the file and its licence.
- These plates are the **test set for the whole reader**, not training data for
  the model. The model trains on single characters from stage 2. The plates are
  what we score the assembled pipeline against in [08_evaluate.md](08_evaluate.md).

## Feeds into

`labels.csv` and the plate folders are read by `evaluate.py` (scoring) and are
the sample images offered in the upload screen. The generator settings live in
`config.py` under the "Plate generation" heading.

## Demo questions this answers

- "Where do your test images come from, and are you allowed to use them?" → we
  draw them; we never photograph other people's plates.
- "How do you know the true answer for each plate?" → we choose the text, so the
  label is written at the same moment the image is.
