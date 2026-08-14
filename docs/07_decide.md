# 07 · Stage 8: decide and cost

**Code:** `src/decide.py` · **Owner:** Victoria

## What it does

Applies the business rule and works out what it costs. No model runs here. Two
jobs:

1. **`decide(...)`** — for one read, choose "bill it" or "send it to a person."
2. **`sweep_cutoffs` / `report`** — across all reads, find the trust cutoff with
   the lowest yearly cost, and write the cost curve.

## Why it matters

This is the point of the whole project. The COO doesn't need our accuracy
number; she needs to know **which reads to trust and what that policy costs.**
The recommendation is one page and it is worth more than the prototype.

## The rule: `decide(text, plate_confidence, cutoff, used_fallback, expected_length)`

Three things send a read to a human, checked in this order:

1. **Wrong character count** — if we expected 6 and got 5, review it.
2. **Fallback was used** — if stage 4 fell back to equal columns, the read is
   low-trust by construction, so review it.
3. **Confidence below the cutoff** — otherwise, if plate confidence is under the
   trust cutoff, review it.

If none of those trip, the read is billed automatically. It returns a `Decision`
with the action and a plain-language reason, which the screens and webcam show.

## The cost model

- **`yearly_cost(reads, cutoff)`** takes the reads measured on our test set,
  splits them into auto-billed (confidence ≥ cutoff) and reviewed (below), and
  counts how many of the auto-billed ones were actually wrong. It scales those
  shares up to the real yearly volume (1,533,000 reads) rather than pretending
  our test set is the whole business. Then:
  - `cost of wrong bills = wrong auto-billed × $8.50`
  - `cost of reviews = reviewed × $0.09`
  - `total = the sum`
- **`sweep_cutoffs`** runs this for every cutoff from 0.50 to 0.99 in steps of
  0.01.
- **`best_cutoff`** picks the lowest total. **`report`** writes
  `cost_by_cutoff.csv`, plots the curve to `cost_by_cutoff.png` (total,
  wrong-bill, and review cost, with the lowest point marked), saves the winner
  to `recommended_cutoff.json`, and prints the recommendation.

Raise the cutoff and fewer wrong bills go out but more reads land on a person's
desk; lower it and the reverse. Somewhere in the middle the yearly cost is
lowest, and that point is the recommendation.

## How to run it

```
# macOS / Linux
python3 -m src.evaluate      # first, to produce results/reads.json
python3 -m src.decide        # then, to sweep the cutoffs

# Windows
python -m src.evaluate
python -m src.decide
```

`decide` reads `results/reads.json` (each read has `correct` and `confidence`),
so `evaluate.py` has to run first.

## The cost inputs

All live in `config.py`:

- `COST_WRONG_BILL = $8.50` — from the case brief (call-center cost).
- `COST_HUMAN_REVIEW = $0.09` — **our own assumption**, 15 seconds at a $22/hour
  loaded rate. Not a client figure. Say so in the business note.
- `READS_PER_YEAR = 1,533,000` — 4,200 cars/day × 365.
- Dispensers avoided: $476,000 one-time (34 sites × $14,000), used to frame
  payback in the write-up.

## Gotchas

- **The $0.09 is an assumption**, and the write-up must flag it. `report` even
  prints a reminder.
- **Confidence must be the minimum character confidence** (set in `infer.py`),
  or this math understates risk.
- **If the curve is flat near the bottom**, the shape matters more than the
  exact cutoff; report the cost 5 points either side, which the sweep gives you.

## Feeds into

`recommended_cutoff.json` and `cost_by_cutoff.csv` are the heart of the one-page
business note. The chosen cutoff also drives the live demo's bill/review labels.

## Demo questions this answers

- "Where does a wrong read cost the client money, and how much?" → a wrong bill
  costs ~$8.50 in call-center time; at 2% error on 1.5M reads that's ~$260k/year
  before any cutoff.
- "What share can Meridian bill without a person looking, and what does the
  queue cost?" → read straight off the recommended cutoff.
