# 12 · Reading the results

How to look at what the pipeline produces and know what it's telling you. This
is the file to read with `results/` open beside you. Every number below is from
the **current fonts-only placeholder run**, so treat the values as examples of
shape and magnitude; the real EMNIST run will change them. What won't change is
how you read them.

## The three accuracy numbers, and why they differ

Open `results/accuracy_by_condition_cnn.csv`:

| condition | cutting_success | character_accuracy | plate_accuracy |
|---|---|---|---|
| blurred | 1.00 | 0.921 | 0.60 |
| clean | 1.00 | 0.871 | 0.425 |
| dim | 1.00 | 0.888 | 0.45 |
| noisy | 1.00 | 0.908 | 0.50 |
| tilted | 1.00 | 0.992 | 0.95 |
| ALL | 1.00 | 0.916 | 0.585 |

Read it like this:

- **Cutting success** is whether stage 4 found the right *number* of characters.
  It's 1.00 everywhere here because the generated plates are clean-edged and easy
  to segment. On real webcam frames this will drop, and when it does, it points
  at a segmentation problem, not the model.
- **Character accuracy** is how often a single character is classified right,
  counted *only* on plates that were cut correctly. This is the model's real
  score. 91.6% overall here.
- **Plate accuracy** is how often the *entire* plate is right. It's far lower
  (58.5%) and that is not a bug. A 6-character plate needs 6 correct reads in a
  row: `0.916^6 ≈ 0.59`. Say that arithmetic out loud whenever someone reacts to
  the drop.

The gap between character accuracy and plate accuracy is the single most
important thing to explain, because it looks alarming and isn't.

## What's already interesting in this run

Two things jump out, and both are good talking points because they show you're
reading the numbers, not just reporting them:

1. **Clean scores *worse* than tilted (87% vs 99% character).** That's backwards
   from intuition and it's a tell that the model was trained on rendered fonts
   that are *too* clean and uniform. It over-learned pristine shapes and gets
   thrown by the crisp clean test plates while doing fine on tilted ones it saw
   variants of. This is exactly the handwriting-to-print gap the project warns
   about, and it's the argument for training on real EMNIST. Watch this row flip
   after the real run.
2. **The model is overconfident.** In `reads.json`, many reads sit at confidence
   1.00. A model this sure of itself, trained on easy data, is a warning sign,
   not a triumph. It's why the recommended trust cutoff below has to be pushed so
   high.

Note these in the write-up. "We found X, here's why, here's what we'll do about
it" scores better than a clean table with no commentary.

## The confusion matrix

`results/confusion_cnn.png` is a 36×36 grid, true label down the side, predicted
across the top. A perfect model is a bright diagonal. Off-diagonal bright spots
are the mix-ups. The terminal also prints the top pairs; in this run they were
`H→I`, `E→4`, `M→1`.

What to say about it: the classic look-alike pairs to expect are `0`/`O`,
`1`/`I`, `8`/`B`, `5`/`S`, `2`/`Z`. If your real run shows those, that's the
model behaving like every OCR system does. If it shows odd pairs like `E→4`
(this run does), that's a sign the training data is off, not the architecture.

## The model comparison

`results/model_comparison.csv` puts every model side by side:

| model | parameters | test_accuracy | training_seconds | device |
|---|---|---|---|---|
| cnn | 1,629,220 | 0.9991 | 118.8 | (now recorded) |
| mlp | 111,076 | 0.9870 | 2.0 | (now recorded) |

- `test_accuracy` here is the *character* classifier's score on its own held-out
  test split (different from the pipeline's per-condition character accuracy
  above, which is measured on assembled plates). Keep the two straight: one is
  "how good is the classifier," the other is "how good is the whole reader."
- The CNN costs ~60× the training time for ~1 point of accuracy. That's a real
  engineering trade to name in the demo.
- The `device`, `trained_at`, and `git_commit` fields now make each row
  reproducible.

## The cost curve

This is the business heart. `results/cost_by_cutoff.csv` sweeps the trust cutoff
from 0.50 to 0.99; `cost_by_cutoff.png` plots it; `recommended_cutoff.json` names
the winner. In this run:

```
recommended cutoff: 0.97
  billed automatically: 42.5%
  sent to review:       57.5%
  wrong bills / year:   0
  cost of wrong bills:  $0
  cost of reviews:      $79,333
  total per year:       $79,333
```

How to read the curve:

- Raise the cutoff → fewer wrong bills but more reviews. Lower it → the reverse.
- The total bottoms out at 0.97 here and is flat from 0.97 to 0.99, so **the
  exact cutoff barely matters near the bottom; the shape does.** Report the cost
  a few points either side to show it's a plateau, not a spike.
- The reason the recommended cutoff is so high is economics: a wrong bill costs
  $8.50 and a review costs $0.09, so a wrong bill is ~94× as expensive. When one
  error type costs 94× the other, the math always pushes you toward "when in
  doubt, send it to a person." That's the sentence the COO needs.
- One caveat to state plainly: the $79k here is almost entirely review cost, and
  it comes from an overconfident model reviewing 57.5% of traffic. A better
  calibrated model (real EMNIST) should let more reads bill automatically at the
  same safety, lowering the review share. Watch that number after the real run.

## The reproducibility stamps

`model_comparison.json` and `run_info.json` now carry the device, a UTC
timestamp, and the git commit. When you quote a number in the report, you can
point at the exact run that produced it. If a teammate gets a different number,
compare the stamps first: different machine, different code, or different data.

## A reading checklist for the real run

When you run `python3 scripts/setup_all.py --skip-download --target 4000`, walk
these in order:

1. Did `cutting_success` stay near 1.00 on generated plates? If not, segmentation
   regressed.
2. Did the `clean` vs `tilted` anomaly flip? It should, once real handwriting is
   in the training set.
3. Is character accuracy still around or above the 75% target? The kickoff target
   is 75% character accuracy.
4. Are the top confusions now the classic look-alike pairs?
5. Did the recommended cutoff come down from 0.97, and did the auto-bill share
   rise? A calibrated model should review less.
6. Do the reproducibility stamps look right (your machine, today's date)?

Anything that moves the wrong way is a finding, and findings are what the
"thinking" part of the grade rewards.
