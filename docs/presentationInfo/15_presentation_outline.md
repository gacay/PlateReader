# Presentation outline + speaker notes

Team HJHJ · ISM 6642 · Meridian plate reader · 10 minutes + 5 for questions

This is the deck content, slide by slide: what goes on the slide, which visual to
use, and what to say. It follows the demo runbook order (recommendation first).
Numbers marked _(placeholder)_ come from the fonts-only run; swap in the real
ones after the training run. When you're ready, I can turn this into a `.pptx`.

Assets to drop in (already in the repo):

- `docs/presentationInfo/pipeline_diagram.svg` — the 8-stage diagram
- `results/cost_by_cutoff.png` — the cost curve
- `results/confusion_cnn.png` — the confusion matrix
- a live rendered plate from the webcam or upload screen for the title

Speaker split: Victoria leads, King drives the machine. Timings sum to ~10 min.

---

## Slide 1 — Title (15s)

**On slide:** "Reading the Road: an automated plate reader for Meridian Access
Systems." Team HJHJ. A screenshot of the reader showing a plate read.

**Say:** "We tested whether a plate reader could replace ticket dispensers at
Meridian's 34 sites. Here's what we found and what we recommend."

---

## Slide 2 — The recommendation (1 min) · Victoria

**On slide, 3 lines:**
- Bill automatically above **97% confidence** _(placeholder)_; review the rest.
- That auto-bills **~43%** of reads and reviews **~57%**, costing **~$79k/yr**
  _(placeholder)_.
- Against **$476,000** in ticket dispensers avoided.

**Say:** Open with the decision, not the method. "If Meridian adopts this, they
bill the confident reads automatically and send the unsure ones to a person. At
our accuracy that's about 43% automatic today, and it costs roughly $79,000 a
year against $476,000 saved on dispensers. The share we can automate rises as the
model improves." Lead with the number the COO cares about.

---

## Slide 3 — How it works (3 min) · Victoria, with the pipeline diagram

**On slide:** `pipeline_diagram.svg` full width.

**Say:** Walk the eight stages briefly, then land on the three decisions worth
defending:
1. "We draw our own plates, so we have the correct answer for every test image
   and can report accuracy by condition. We never photograph other people's
   plates — that's a legal line."
2. "One sizing function is shared by training and by the live camera, with a test
   that fails if they ever drift apart. That's the bug that sinks most projects
   like this."
3. "The design lever is the trust cutoff, not the accuracy number. That's what
   turns a model into a business policy."

---

## Slide 4 — Live run (3 min) · King drives

**On slide:** minimal — a title like "Live read" so the screen focus is the app.

**Do, in order:**
- Webcam first. Hold a card in the box, let the read settle to green, point out
  the plate graphic below and the BILL/REVIEW decision.
- Take a card from the audience or instructor if offered. This is the whole point
  of having a camera.
- Then the deliberate failure card. Show it break, and say which kind of failure
  it is: cutting (wrong character count) or reading (wrong character).

**Say:** "Notice the read has to agree across several frames before it commits,
the way a real gate camera watches a car for a few seconds. And notice a
low-confidence character turns the whole plate to review rather than guessing."

**Backup:** if the camera fails, switch to the upload screen — same code, same
result — and say so out loud. If the laptop dies, play the recording.

---

## Slide 5 — Accuracy by condition (1 min) · King

**On slide:** the per-condition table (from `accuracy_by_condition_cnn.csv`).

**Say:** State conditions with every number. "Character accuracy is X% overall
_(placeholder)_, above our 75% target. Plate accuracy is lower, and that's
arithmetic: six characters must all be right, so 0.9-ish to the sixth power lands
near half. We put that math on the next slide so nobody reads the drop as a bug."

---

## Slide 6 — Why plate accuracy looks low (30s) · King

**On slide, one equation:** `character 0.916 → plate 0.916^6 ≈ 0.59`
_(placeholder)_.

**Say:** "A plate is only right when every character is right. That's why plate
accuracy is far below character accuracy. It's expected, and it's why the trust
cutoff and human review matter."

---

## Slide 7 — What the model confuses (1 min) · King

**On slide:** `confusion_cnn.png`, with the top mix-up pairs called out.

**Say:** "Every OCR system confuses look-alikes — 0 and O, 1 and I, 8 and B. Ours
does too _(confirm pairs from the real run)_. We flag any low-confidence character
in the output instead of hiding it, so a likely-wrong read is visible before it's
billed."

---

## Slide 7b — Two models: baseline vs CNN (1 min) · King

**On slide:** the comparison table (from `model_comparison.csv`):

| Model | Parameters | Character test accuracy | Training time |
|---|---|---|---|
| MLP (baseline) | 111,076 | _(placeholder)_ | ~2s |
| CNN (shipped) | 1,629,220 | _(placeholder)_ | ~2–3 min |
| CNN (Plate Font) | 1,629,220 | _(placeholder)_ | ~2–3 min |

**Say:** "We trained three. The MLP is a plain fully-connected network — fast, but
it treats every pixel independently. The CNN keeps the shape of the character,
which is why it reads better. The third, CNN (Plate Font), is the same CNN
trained only on printed fonts instead of handwriting, to test whether matching
the *kind* of lettering real plates use closes the gap. That comparison is itself
a result — it shows how much of the error is the model versus the data it learned
from."

**Demo option:** switch the model dropdown in the upload screen from CNN to MLP
on the same plate and let the audience watch the confidence and the read change.
The webcam does the same with `--model mlp`. This makes the difference concrete
instead of a table.

**Reproducibility aside:** we ran both models on more than one machine; the
recorded times record the device, so a slow CPU run and a fast GPU run don't get
confused. That's in `model_comparison_all_machines.csv`.

---

## Slide 8 — The cost curve (1 min) · Victoria

**On slide:** `cost_by_cutoff.png`.

**Say:** "This is the business heart. Raise the cutoff, fewer wrong bills but more
reviews; lower it, the reverse. A wrong bill costs $8.50, a review costs 9 cents,
so a wrong bill is about 94 times as expensive. When one error costs 94× the
other, you bill only when very sure and review the rest. The curve is flat near
the bottom, so the exact cutoff matters less than the policy."

---

## Slide 9 — Limits, stated plainly (30s) · Victoria

**On slide, bullets:**
- We assume the plate is already cropped; we don't find it in a full photo.
- We don't read moving cars, state names, or lowercase.
- The $0.09 review cost is our assumption, not a client figure.

**Say:** "We'd rather name our limits than be asked. Each of these is a scoped
decision, not an oversight." If there's time or a question, pull up a real-plate
capture from `real_world_examples/` and name the failure: the Florida logo is a
cutting error, the New Jersey gradient is a thresholding error, the Pennsylvania
font is a reading error. Full analysis in
[16_real_world_findings.md](16_real_world_findings.md).

---

## Slide 10 — What four more weeks would buy (1 min) · Victoria

**On slide, ranked:**
1. Use the digital image directly (upload path) when the plate is already a file.
2. Train on real plate fonts / plate images to close the font-domain gap.
3. A segmentation-free CRNN + CTC reader — the industry approach.
4. A trained plate detector to replace the guide box.

**Say:** Close on momentum. "Ranked by impact, and grounded in what we learned
testing on real plates. The honest ceiling is our architecture — production ALPR
uses end-to-end deep learning trained on real plates — and we can say exactly why
and what we'd change." Engineering findings and the industry comparison are in
[17_engineering_findings.md](17_engineering_findings.md).

---

## Slide 11 — Q&A / appendix (held in reserve)

Keep these ready but off the main flow. The instructor's expected questions and
where the answers live:

| Question | Where to point |
|---|---|
| Show the training code | `src/train.py`, curves in `results/train_log_cnn.csv` |
| Learning rate and why | `src/config.py`, 0.001, Adam |
| How many layers | `src/model.py`, 2 conv + 2 fully connected |
| Train/val/test sizes and class spread | printed by `train.py`, `model_comparison.csv` |
| Where a wrong read costs money | `src/decide.py`, $8.50 per wrong bill |
| Show a failure, cutting or reading | the deliberate card + `results/reads.json` |

**Rule for Q&A:** everyone answers for the parts they own. "I don't know, here's
where I'd look" beats a guess.

---

## Timing check

2 + 3 + 3 + 1 + 0.5 + 1 + 1 + 0.5 + 1 ≈ 10 minutes, leaving the live run and the
cost curve as the two anchors. If you run long, cut slides 6 and 9 to one line
each on their neighbors; never cut the live run or the recommendation.
