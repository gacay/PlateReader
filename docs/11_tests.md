# 11 · The guards: `tests/`

**Code:** `tests/test_normalize.py` and `tests/test_pipeline.py`

## What they are

Small, fast checks that catch the three ways this project is most likely to
break silently: sizing drift, cutting errors, and the EMNIST orientation bug.
They run in seconds and need no trained model.

```
# macOS / Linux
python3 -m pytest tests/ -v

# Windows
python -m pytest tests/ -v
```

## Why they matter

The Definition of Done says anything that touches sizing or cutting must pass
these tests. More to the point, the failures these guard against don't announce
themselves. Sizing drift shows up as high validation accuracy and real pictures
that fail. A doubled transpose shows up as a model that trained "fine" on
sideways characters. These tests turn silent failures into loud ones.

## `test_normalize.py` — the sizing guards

The important file. It proves there is exactly one sizing function and that it
behaves identically on a training image and a camera crop.

- **`test_storage_roundtrip_loses_nothing`** — the core check. Takes a rendered
  character, runs it through the live inference path, saves it as bytes the way
  training data is stored, scales it back the way `train.py` does, and asserts
  the numbers barely moved. This is the proof that the two paths see the same
  thing. **If this fails, stop and fix it before trusting any accuracy number.**
- **`test_position_does_not_matter`** — the same shape at three positions lands
  in the same place. If it fails, a character sitting slightly left in a frame
  looks like a different character to the model.
- **`test_crop_size_does_not_matter`** — tight crop and loose crop end up the
  same. This is the everyday case, since stage 4 doesn't make uniform boxes.
- **`test_scale_does_not_matter`** — a shape drawn twice as large normalizes to
  the same thing.
- **`test_polarity_is_fixed_automatically`** — dark-on-light is inverted, not
  read as blank.
- **`test_normalizing_twice_changes_almost_nothing`** — the drift guard.
  Running the function on its own output gives nearly the same image, so the
  crop box can't creep a pixel per pass.
- Plus small unit checks on `crop_to_ink`, `resize_keep_shape`,
  `center_by_mass`, and the empty-crop case (which must not crash mid-demo).

## `test_pipeline.py` — generation, cutting, and EMNIST

- **Plate generation:** the text matches the layout, and a drawn plate has both
  black ink and white background.
- **Cutting:** binary puts ink in white; clean plates cut into the right number
  of characters; boxes come back left-to-right; the equal-column fallback
  returns the expected count; a plate frame (wider than 40% of the plate) is
  dropped, not read as a character.
- **EMNIST:** lowercase folds into capitals (or drops if asked); balancing evens
  the classes; a fixed seed gives the same split every run; and
  `test_orientation_check_catches_sideways_images` feeds the checker
  deliberately sideways images and confirms it raises, so problem 1 in
  `emnist_loader` can't come back quietly.
- **End to end:** a skippable check that every row in `labels.csv` points at a
  file that exists on disk (skipped until you've run the generator).

## Gotchas

- Some tests render characters, so they need the fonts from `fonts_dataset.py`
  (i.e. matplotlib installed). That's already in `requirements.txt`.
- The end-to-end manifest test is skipped until `generate_plates` has run; that
  skip is expected on a fresh clone, not a failure.

## Demo relevance

If asked "how do you know the pipeline is correct," these are the answer: the
guards prove the two sizing paths agree, that cutting counts are right, and that
EMNIST is loaded upright, all without needing a trained model.
