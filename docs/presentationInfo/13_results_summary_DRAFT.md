# Results summary (DRAFT)

Team HJHJ · ISM 6642 · Meridian plate reader · PR-22

> Draft. Every number marked _(placeholder)_ comes from the fonts-only test run
> and must be replaced after `python3 scripts/setup_all.py --skip-download
> --target 4000`. The structure and the sentences stay; only the figures change.
> Owner: King.

## What we built

A reader that takes a cropped license-plate image, from a file or a live webcam,
and returns the plate text with a confidence for every character, then decides
whether the read is trustworthy enough to bill automatically or should go to a
person. It runs in eight stages: generate test plates, build a 36-class
character dataset from EMNIST plus rendered fonts, threshold, cut into
characters, size and center, classify with a CNN, join into a plate with a
confidence, and apply the billing rule.

We report every number with the condition it was measured under. A number
without its conditions is not in this summary.

## How we measured

We generated 1,000 plates, 200 in each of five conditions (clean, blurred,
noisy, tilted, dim), with the true text attached to each. We scored the assembled
reader on these plates and counted three things separately: whether the plate was
cut into the right number of characters (cutting success), whether each character
was classified correctly on correctly-cut plates (character accuracy), and
whether the whole plate was exactly right (plate accuracy).

## Headline numbers _(placeholder — fonts-only run)_

| Condition | Cutting success | Character accuracy | Plate accuracy |
|---|---|---|---|
| Clean | 100% | 87.1% | 42.5% |
| Blurred | 100% | 92.1% | 60.0% |
| Noisy | 100% | 90.8% | 50.0% |
| Tilted | 100% | 99.2% | 95.0% |
| Dim | 100% | 88.8% | 45.0% |
| **All** | **100%** | **91.6%** | **58.5%** |

Character accuracy of 91.6% clears our 75% target. _(Confirm after the real
run.)_

## Why plate accuracy is far below character accuracy

This is arithmetic, not a defect. A six-character plate is only correct when all
six characters are correct, so at 91.6% per character the expected plate accuracy
is `0.916 ^ 6 ≈ 59%`, which matches the 58.5% we measured. We flag this because
the drop looks like a bug and is not one.

## Failure modes we observed

We name at least three, as the rubric asks:

1. **Look-alike characters.** The confusion matrix shows the model mixing up
   visually similar characters. _(In the real run, expect and report the classic
   pairs: `0`/`O`, `1`/`I`, `8`/`B`, `5`/`S`, `2`/`Z`.)_ In the placeholder run
   the top mix-ups were `H→I`, `E→4`, `M→1`, which points at training data rather
   than the model.
2. **The handwriting-to-print gap.** In the placeholder run, clean plates scored
   *worse* than tilted ones (87% vs 99% character), a sign the fonts-only
   training set is too uniform. Mixing real EMNIST handwriting and rendered fonts
   is our fix, and we report accuracy with and without. _(Update with the real
   comparison.)_
3. **Cutting versus reading.** A wrong character count is a cutting error and no
   amount of retraining fixes it, so we count it separately. On generated plates
   cutting success was 100%; on live webcam frames it is lower, and that is where
   most real-world plate errors will originate.

We also ran the webcam against photos of real US plates and documented exactly
where and why it breaks (state logos in the character row, graduated backgrounds,
embossed state fonts). See
[16_real_world_findings.md](16_real_world_findings.md); those failures confirm
our stated scope rather than contradict it.

## Model comparison _(placeholder)_

| Model | Parameters | Character test accuracy | Training time |
|---|---|---|---|
| CNN | 1,629,220 | 99.9% | 118.8s |
| MLP | 111,076 | 98.7% | 2.0s |

The CNN costs roughly 60× the training time for about one point of accuracy. We
ship the CNN but kept the MLP as a fast baseline for iteration. Both runs record
their device, date, and code commit, so the numbers are reproducible.

## Limits we are explicit about

- We assume the plate is already cropped. We do not locate it inside a photo of a
  car; the webcam guide box stands in for that step.
- We do not read moving cars, state names, stickers, frames, or lowercase.
- The review cost used in the business case is our own assumption
  ($0.09 per review), not a client figure.

## What the numbers mean for the client

At the recommended trust cutoff, Meridian can bill a share of reads automatically
and route the rest to a person. The cost of that policy, and the recommendation,
are in the one-page business note (PR-21). The short version: because a wrong
bill costs far more than a review, the economics favor a cautious cutoff.
