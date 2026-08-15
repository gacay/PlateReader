# Plate reader: why M's and V's aren't captured

Findings from a code + data review of `plate-reader`, focused on the latest capture
(`results/captures/20260813_193845_upload/`, the Pennsylvania **LUVMYKS** upload that
read as **LUYXYKS**).

Short version: there are **two separate bugs**, and both happen to hit M hardest. Neither
one is the model "not knowing" M or V. When I feed the trained CNN a clean, normal-width
M or V it nails them (M 0.999, V 1.00). The letters get destroyed *before* they reach the
classifier, in the normalize/segment stages.

![Two root causes](real_world_examples/10_M_V_misread_diagnosis.png)

*Left half: Bug A on a generated plate — the seg crop of M/H is re-inverted by normalize
and the model sees a V / I. Right half: Bug B on the live LUVMYKS crops — the narrow V/M
collapse to Y/X, and widening the same crop 2× restores V 1.00 / M 1.00.*

---

## 1. What the code actually does (the pipeline)

It's an 8-stage plate reader. Each stage takes one thing and hands the next stage another.

| # | Stage | File | In → Out |
|---|-------|------|----------|
| 1 | Make plate images | `generate_plates.py` | text you pick → plate PNGs + true text (DejaVuSans-Bold, 5 conditions: clean/blurred/noisy/tilted/dim) |
| 2 | Build char data | `emnist_loader.py`, `fonts_dataset.py` | EMNIST handwriting + rendered fonts → balanced 36-class train/val/test (`chars.npz`) |
| 3 | Threshold | `segment.py` | plate photo → white ink on black (Otsu, or adaptive in "robust" mode) |
| 4 | Cut | `segment.py` | binary plate → character boxes, left-to-right, row-aligned |
| 5 | Size & center | `normalize.py` | one char box → 28×28 image in training format |
| 6 | Classify | `model.py`, `train.py` | 28×28 → character + confidence (PlateMLP or PlateCNN) |
| 7 | Join | `infer.py` | all predictions → plate text + plate confidence (the **minimum** char confidence) |
| 8 | Decide | `decide.py` | text + confidence → auto-bill, or send to a human at the 0.85 cutoff |

The design is sound. The 36 classes are digits `0-9` + capitals `A-Z`, lowercase folded
into capitals. There's a real emphasis on training and inference sharing the *same*
`normalize_char` so they don't drift. Three models exist: `mlp` (baseline), `cnn` (ships),
and `cnn_font` (same CNN, font-heavy training). The latest capture used `cnn`.

That shared-normalize discipline is exactly right, which is why it's worth flagging that
the bug lives *inside* the shared normalize step.

---

## 2. The symptom

Latest capture, ground truth **LUVMYKS**, read as **LUYXYKS**:

- `L → L`  ✓
- `U → U`  ✓
- **`V → Y`**  ✗ (conf 0.86)
- **`M → X`**  ✗ (conf 0.57)
- `Y → Y`  ✓
- `K → K`  ✓
- `S → S`  ✓

The saved character crops (`char_2_Y.png`, `char_3_X.png`) look like a perfectly clean V
and M to the eye. So the segmentation *found* the right pixels. The failure is downstream.

I also looked at the aggregate metrics you already have in `results/`. Both
`confusion_cnn.npy` and `reads.json` (1,000 scored plates) show the **same 7 classes**
collapsing while every other class is near-perfect:

```
2 → Z     E → Y     F → 7     H → I     L → I     M → V     N → I
```

That "perfect or catastrophic" split across exactly 7 letters is the tell. A model that
was genuinely weak would smear its errors around. This is a preprocessing bug hitting a
specific set of letters. And note **E is in the list** — E is one of the *most common*
letters in EMNIST, so this can't be a "not enough training data" story.

---

## 3. Bug A — a false image inversion (this is what tanks your metrics)

**Where:** `normalize.py`, `to_ink_on_black()`.

```python
border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
if border.mean() > gray.mean():
    gray = gray.max() - gray          # <-- inverts the image
```

The intent is reasonable: "if the edge of the crop is brighter than the middle, the photo
is dark-ink-on-light, so flip it." The problem is the *test*. For a **bold letter that
fills its bounding box to the edges** — M, N, H, E, F, L — the outer ring of pixels is
mostly ink (bright), so `border.mean() > gray.mean()` is true, and the character gets
**inverted even though it was already the right way round.**

Inverting a letter swaps its strokes and its gaps. The negative space of an M looks like a
V. The negative space of an H looks like an I. That's precisely the confusion table above.

I verified this two ways on your actual `cnn.pt` weights and your actual segmentation code:

1. I checked which letters `to_ink_on_black` flips on clean generated plates. It flips
   **exactly `{E, F, H, L, M, N}`** — 6 of the 7 broken classes. Every other letter is
   left alone.
2. I ran the full segment → normalize → classify path on generated plates and swapped only
   the polarity logic:

   | Version | Correct (of 36) | Still wrong |
   |---|---|---|
   | Current code | 29 / 36 | 2, E, F, H, L, M, N |
   | Trust segmentation's polarity (don't re-invert) | **35 / 36** | 2 only |

Removing the false inversion fixes **E, F, H, L, M, N** outright and jumps accuracy from
29/36 to 35/36. Only `2 → Z` remains, which is a genuine shape similarity, not this bug.

**Why "trust segmentation" is safe here:** every path that feeds `normalize_char` already
produces white-ink-on-black — `segment.to_binary` uses `THRESH_BINARY_INV` and then
force-corrects polarity, the font renderer draws white on a black canvas, and EMNIST is
white on black. So in this codebase the inversion branch can *only* fire as a false
positive. It never helps; it only corrupts box-filling letters.

**Fix options, in order of preference:**

- **Best:** since the crop polarity is already guaranteed upstream, drop the
  border-vs-mean guess in the pipeline path (or gate it behind an explicit
  `assume_ink_on_black=True` argument that `classify_crops` and `fonts_dataset` pass).
- If you want to keep an auto-guess for stray external images, make it robust to
  box-filling glyphs: sample a thin margin *outside* the ink (pad the crop by a few black
  pixels before measuring the border), or decide polarity once per whole plate in
  `segment.to_binary` rather than per tight character crop.

This bug alone is why your confusion matrix, `reads.json`, and every accuracy number in
`results/` currently understate the model. The `cnn` model is much better than the
metrics say.

---

## 4. Bug B — the live LUVMYKS capture (narrow plate font, out of distribution)

Bug A explains the generated-plate metrics. But the crops from your **real** upload were
**not** inverted (I checked — their borders are dark, so `to_ink_on_black` leaves them
alone). So the LUVMYKS misread has a *second, independent* cause.

The Pennsylvania plate uses a **tall, narrow, heavy** typeface. The character crops come
out at height:width ≈ **2.2–2.5** — much narrower than anything in training. EMNIST
handwriting and the DejaVu/Arial fonts in `fonts_dataset.py` are all roughly
normal-width. `normalize_char` correctly preserves aspect ratio (you *don't* want to
stretch a `1` into a square), so it faithfully feeds the model a very narrow M and V —
and at ~10px wide, the features that separate them from other letters disappear:

- a narrow **V**'s two thick strokes merge into a stem → the model sees a **Y**
- a narrow **M**'s center notch fills in → the model sees **X** / **H**

Proof, again on your real crops and real weights: I horizontally widened the crops back
toward normal letter proportions and re-ran the same model, no retraining:

| Crop (from the capture) | As-is | Widened ~2× |
|---|---|---|
| the V (`char_2`) | **Y** 0.86 | **V** 1.00 ✓ |
| the M (`char_3`) | **X** 0.57 | **M** 1.00 ✓ |
| the U (`char_1`) | U 0.37 (shaky) | U 0.98 ✓ |

Same pixels, same model — only the width changed. So this is a train/inference
**distribution gap**, not a model-capacity problem. The model knows M and V; it has just
never seen them this narrow.

**Fix options:**

- **Best:** add condensed / plate-style fonts to `fonts_dataset.available_fonts()`
  (e.g. a DIN / license-plate face, Arial Narrow, a condensed grotesque) and retrain, so
  narrow glyphs are in-distribution. This is exactly what `cnn_font` is *for* — its current
  font list just doesn't include any narrow faces, so it fails here too.
- **Cheaper stopgap:** in `normalize_char`, clamp extreme aspect ratios — if a crop is
  much taller than it is wide, cap how narrow the ink box is allowed to get (add side
  padding rather than letting width collapse below, say, 0.45 × height). Test this against
  `I`/`1` so you don't regress the genuinely-thin characters.
- Train-time augmentation that randomly squeezes character width would also cover this.

---

## 5. Recommended order of work

1. **Fix Bug A first.** It's a one-function change, it's fully proven, and it's silently
   corrupting every metric in `results/`. Re-run `python -m src.evaluate` afterward — the
   confusion matrix should go from 7 broken classes to ~1.
2. **Add a regression test.** In the spirit of `test_normalize.py`: assert that a
   known white-on-black M crop survives `normalize_char` without inverting, and that
   `classify_crops` reads a rendered M as M.
3. **Then address Bug B** with condensed fonts in training (or the aspect-ratio clamp as a
   stopgap) so real captures like this PA plate land in-distribution.
4. Re-capture LUVMYKS and confirm V and M read correctly end to end.

None of this requires touching the model architecture. The CNN is fine.

---

*Evidence for every number here (per-class recall, the inversion set, the 29→35 fix, the
widening test) was produced by running your own `cnn.pt` weights through your own
`segment.py` / `normalize.py` on the generated plates and on the LUVMYKS crops. Happy to
share the probe scripts.*
