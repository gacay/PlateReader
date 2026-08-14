# 04 · Stage 5: size and center

**Code:** `src/normalize.py` · **Owner:** Joel

This is the most important file in the repository. Read this one carefully.

## What it does

Takes a single character crop of any size and returns a 28×28 float image scaled
the exact way the model expects: white ink on black, fit into a 20×20 box,
centered by center of mass in a 28×28 field, pixel values near −1 to 1.

## Why it is the most important file

Training images and live camera crops **must** go through exactly the same
sizing steps. If the two paths ever grow their own copies of this code and drift
apart, the model scores beautifully in validation and falls apart on real
pictures, and the validation number gives you no warning. This is **Risk 3** in
the kickoff document ("sizing drift").

The defense is simple and strict: there is one function, `normalize_char`, and
both the training data (via `fonts_dataset.py`) and the live path (via
`infer.py`) import it. Neither path is allowed a private copy. A test proves a
training image survives a round trip through the live path unchanged
(see [11_tests.md](11_tests.md)).

The steps match the classic MNIST preparation: fit the ink into a 20×20 box,
keep the aspect ratio, then center by center of mass in a 28×28 field.

## The pipeline, step by step

`normalize_char(gray)` runs these in order:

1. **`to_ink_on_black`** makes sure ink is bright and background is dark. It
   decides by looking at the border pixels: if the edge of the crop is brighter
   than the middle, the image is inverted (dark ink on light paper) and gets
   flipped. EMNIST is white-on-black, so everything must match that.
2. **Scale to 0–1** before any geometry, so thresholds mean the same thing for
   an 8-bit photo and a float tensor.
3. **Speckle floor**: zero out anything below 10% of the brightest pixel. This
   removes camera grain that would otherwise widen the crop box. The floor is a
   *share* of the brightest pixel, not a fixed number, so a dim crop isn't wiped
   out, and it's deliberately low so it doesn't eat the soft edge left by
   resizing.
4. **`crop_to_ink`** drops the empty rows and columns around the character.
   Without this, a character in a big blank crop would be shrunk far more than
   the same character in a tight crop, and the model would see two different
   pictures of one letter.
5. **`resize_keep_shape`** scales the longer side to 20 pixels and keeps the
   proportions. Stretching a `1` into a square would make it look like an `8`,
   so the aspect ratio is preserved.
6. **`center_by_mass`** pastes into a 28×28 black field and shifts so the center
   of mass lands in the middle. Center of mass beats center of bounding box
   here: a `J` has most of its ink on the left, and EMNIST centers by mass, so
   we do too.
7. **Scale to the model's range**: `(img - 0.5) / 0.5`, landing near −1 to 1.
   The same `PIXEL_MEAN` and `PIXEL_STD` from `config.py` are used by `train.py`,
   so the two cannot drift.

`batch_normalize(chars)` just runs `normalize_char` over a list and stacks the
results. This is what `infer.py` calls.

## The one subtle design choice: idempotence

Running `normalize_char` on its own output should give back very nearly the same
image. That's why the speckle floor and the crop threshold are set low: a higher
threshold would eat the soft resize edge and move the crop box by a pixel every
pass, so the function would give a slightly different answer each time it ran.
That slow drift would quietly break the guarantee this whole file exists to
provide. A test (`test_normalizing_twice_changes_almost_nothing`) locks it down.

## Gotchas

- **Don't add a second normalization anywhere.** If you find yourself resizing
  or centering a character outside this file, stop; that's exactly the drift
  this file prevents.
- **`IMG_SIZE` and `INK_BOX` are a contract.** They live in `config.py`. If you
  change them you must retrain, because the saved weights assume them.
- **A blank crop returns a blank field**, not an error, so a bad frame during a
  demo doesn't crash the app.

## Feeds into

Output goes straight to the classifier in `infer.py` (stage 7) and is the format
`train.py` (stage 6) trains on. It's the pinch point every image passes through.

## Demo questions this answers

- "How do you make sure the model sees training images and camera images the
  same way?" → one shared sizing function, proven by a round-trip test.
- "Why 28×28 and a 20×20 inner box?" → it matches the EMNIST/MNIST preparation
  the model learned on.
