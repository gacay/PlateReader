# 03 · Stages 3 and 4: threshold and cut

**Code:** `src/segment.py` · **Owner:** Javier

Two stages live in one file because they always run together: first make the
picture black and white (stage 3), then find each character as a separate blob
(stage 4).

## What it does

Takes a plate picture and returns a list of character crops in reading order,
plus the black-and-white image for the debug view.

```
gray plate image  ->  binary (white ink on black)  ->  [crop, crop, crop, ...]
```

## Why it matters

**A mistake here is not a model mistake.** If a 6-character plate comes back as
5 crops, no amount of retraining will fix it, because the model never sees the
missing character. That's why the reader flags a count mismatch instead of
guessing, and why `evaluate.py` counts cutting errors separately from reading
errors. A cutting bug that masqueraded as a model problem would send us
retraining for days with nothing to show.

## Stage 3: `to_binary(gray, adaptive=False)`

Turns the plate black and white so the characters stand out. Steps in order:
grayscale, a light Gaussian blur, a threshold, then make the ink white on black
(to match how EMNIST stores characters).

Two threshold methods, chosen by where the picture came from:

- **Otsu** (default) picks one cutoff for the whole image from the image itself.
  Great for even lighting, which is what an uploaded file usually has.
- **Adaptive Gaussian** picks a cutoff per small region. Room lighting at a demo
  is patchy and glare on a printed card breaks a single global cutoff, so this is
  the intended method for webcam frames.

`to_binary` also has three preprocessing options for real-world captures, all off
by default so files and the generated-plate tests are unchanged:

- `flatten` divides out a slow background gradient or sun spot (flat-field
  correction).
- `clahe` equalises local contrast so one bright patch can't dominate.
- `suppress_specular` neutralises large glare blobs before thresholding, while
  leaving thin bright strokes alone.

`read_plate(..., robust=True)` bundles the combination that testing showed
actually works, **adaptive + glare suppression**. The webcam turns this on by
default and toggles it live with `t`; the upload screen has a checkbox. Flatten
and CLAHE are available but excluded from the bundle because they over-processed
high-contrast plates. The measured comparison is in
[presentationInfo/16_real_world_findings.md](presentationInfo/16_real_world_findings.md).

After thresholding it does two cleanups: flips the polarity if most of the image
came out white (a backwards guess), and closes 1-pixel gaps with a morphological
close so a character split by compression stays one blob.

## Stage 4: `find_boxes(binary, ...)`

Labels every group of touching white pixels (`connectedComponentsWithStats`),
then throws away the junk. Raw blobs include bolt holes, dirt, the plate frame,
and the dot inside a letter. The filters, all stated as fractions of the plate
size so they work on a 520-pixel render and a webcam frame without retuning:

- Drop blobs shorter than 30% of plate height or taller than 98%.
- Drop blobs wider than 40% of plate width (almost always the border).
- Drop blobs under 40 pixels (speckle).
- Then sort left to right and merge boxes that overlap sideways (catches a
  character broken into two pieces).

The result comes back in reading order.

### Plate localization: find the plate before reading it

`locate_plate` (used when `read_plate(..., locate=True)`, which the webcam turns
on) handles a crop that is much bigger than the plate, like a hand-held plate in
the guide box with fingers and background around it. Reading such a crop directly
fires boxes on the clutter. Instead we first find the plate: character-shaped
blobs form a horizontal line, clutter does not, so we keep the character-shaped
blobs, group them into lines, take the widest line, drop height outliers and
blobs past a big horizontal gap, and return its bounding box. Segmentation then
crops to that rectangle and thresholds it locally, so the fingers and background
never reach the character finder.

It's best-effort: when no plate is found it reads the whole crop as before, so it
never regresses. Measured on a real capture it cut a phantom finger character and
constrained the read to the plate. The located rectangle shows in cyan in the
webcam debug view. Guarded by `test_locate_masks_out_the_clutter`.

### Row alignment: focus on the character row

Real plates carry a state name and registration stickers on top and a slogan or
dealer-frame text on the bottom. When those survive thresholding, they get read
as extra characters, which is what happened on the California "CRABLGZ" capture
in the real-world findings.

`dominant_row_band` fixes this. The real characters are the tallest blobs and
share a common top and bottom; the other text sits on different rows. The step
seeds a band on the tallest blobs (anything at least 60% of the tallest), takes
the median top and bottom so one merged outlier can't skew it, and then keeps
only blobs whose vertical center falls inside that band. Everything above and
below the character row is dropped.

It's on by default (`row_align=True`) and it's safe: on a plain generated plate
every blob is already on one row, so the band spans them all and nothing is
removed. It only bites when there really is off-row text. Guarded by
`test_row_align_drops_off_row_text` and `test_row_align_keeps_a_single_clean_row`.

## Putting them together: `segment_plate(gray, expected=None, adaptive=False)`

Runs both stages. The `expected` argument is the safety net:

1. Threshold and find boxes.
2. If `expected` is given and the count is wrong, **retry with the adaptive
   threshold**. Bad lighting is the usual culprit and adaptive often rescues it.
3. If the count is still wrong, **fall back to equal-column splitting**: slice
   the plate into `expected` equal columns. This is marked with
   `used_fallback=True`.

The fallback is deliberately a last resort. Equal columns only work when every
character is the same width, which is false for a `1` next to a `W`. A read that
used the fallback is flagged and sent to a human by `decide.py`, never billed.

## How to run / see it

There's no standalone CLI; it's called by `infer.py`. To see it working, run the
upload screen with "Show the black and white view" ticked, or the webcam with
the `d` debug key. `draw_boxes(...)` renders the found boxes for those views.

## Gotchas

- **Touching characters.** If two characters touch, they become one blob and the
  count comes up short. Fix the source (bigger gap in the generator) rather than
  the model.
- **The frame read as a character.** A plate border can survive if it's thinner
  than the width filter expects. The width-fraction filter handles the common
  case; a test (`test_border_blob_is_dropped`) guards it.
- **`used_fallback` is a warning, not a success.** If you see it, the read is
  low-trust by construction.

## Feeds into

Crops go to `normalize.py` (stage 5) and then the classifier. `used_fallback`
travels all the way to `decide.py` (stage 8), where it forces a human review.

## Demo questions this answers

- "Show me a failure and tell me whether it was a cutting mistake or a reading
  mistake." → cutting errors have the wrong crop count; reading errors have the
  right count but a wrong character.
- "Why not just slice the plate into equal columns?" → characters aren't equal
  width; a bad slice hands the model garbage and still returns a confident
  answer, so we only use it as a flagged last resort.
