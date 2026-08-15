"""
The test that stops risk 3 in the kickoff document.

Sizing drift is the most common cause of a prototype that scores well in
validation and falls apart on real pictures. It happens when the training path
and the live path each grow their own copy of the sizing code.

These tests prove there is one copy and that it behaves the same on a training
image and on a camera crop.

Run:
    python -m pytest tests/ -v
"""

import numpy as np
import pytest

from src.config import IMG_SIZE, INK_BOX
from src.normalize import (
    center_by_mass, crop_to_ink, normalize_char, resize_keep_shape, to_ink_on_black,
)


def make_char(canvas=80, span=40, thickness=8, offset=(0, 0)):
    """
    A cross shape standing in for a character, white on black.

    `canvas` is the size of the crop and `span` is the size of the shape inside
    it, so the two can be varied on their own. That matters: a test that changes
    both at once is really testing 2 different shapes.
    """
    img = np.zeros((canvas, canvas), dtype=np.uint8)
    cy = canvas // 2 + offset[0]
    cx = canvas // 2 + offset[1]
    half = span // 2
    t = thickness // 2
    img[cy - t:cy + t, cx - half:cx + half] = 255
    img[cy - half:cy + half, cx - t:cx + t] = 255
    return img


def test_output_shape_and_range():
    """Every crop comes back as a 28 by 28 float in the model's range."""
    out = normalize_char(make_char())
    assert out.shape == (IMG_SIZE, IMG_SIZE)
    assert out.dtype == np.float32
    assert out.min() >= -1.01 and out.max() <= 1.01


def test_position_does_not_matter():
    """
    The same character at 3 positions inside the crop lands in the same place.

    If this fails, a character that sits slightly left in a camera frame looks
    like a different character to the model.
    """
    base = normalize_char(make_char(offset=(0, 0)))
    left = normalize_char(make_char(offset=(0, -14)))
    down = normalize_char(make_char(offset=(12, 0)))
    assert np.abs(base - left).mean() < 0.05
    assert np.abs(base - down).mean() < 0.05


def test_crop_size_does_not_matter():
    """
    The same shape in a tight crop and in a loose crop ends up the same.

    The cutting step in stage 4 does not produce boxes of a consistent size, so
    this is the everyday case, not an edge case.
    """
    tight = normalize_char(make_char(canvas=48, span=40, thickness=8))
    loose = normalize_char(make_char(canvas=140, span=40, thickness=8))
    assert np.abs(tight - loose).mean() < 0.10


def test_scale_does_not_matter():
    """A shape drawn twice as large ends up the same after normalizing."""
    small = normalize_char(make_char(canvas=60, span=30, thickness=6))
    big = normalize_char(make_char(canvas=120, span=60, thickness=12))
    assert np.abs(small - big).mean() < 0.12


def test_polarity_guess_is_opt_in():
    """
    The border-vs-mean polarity guess is available on request and still works on
    a non-box-filling shape: a dark-on-light cross is inverted to match the
    white-on-black one when assume_ink_on_black=False.
    """
    white_on_black = make_char()
    black_on_white = 255 - white_on_black
    a = normalize_char(white_on_black, assume_ink_on_black=False)
    b = normalize_char(black_on_white, assume_ink_on_black=False)
    assert np.abs(a - b).mean() < 0.05


def test_box_filling_letter_is_not_inverted():
    """
    A bold, box-filling white-on-black letter must survive normalize unchanged.

    This is the guard for the M-reads-as-V bug. The strokes of a solid letter run
    along the edges of its tight crop, so the border is mostly ink and the old
    auto-guess flipped it; the model then saw the negative space (an inverted M
    looks like a V, an inverted H like an I). With the pipeline default
    (assume_ink_on_black=True) the image is trusted and left alone.
    """
    # An H-like glyph, white on black: two thick legs touching the left, right,
    # top and bottom edges, plus a crossbar. Its border is mostly ink, which is
    # exactly the condition that made the old border-vs-mean guess misfire.
    glyph = np.zeros((40, 40), dtype=np.uint8)
    glyph[:, 0:10] = 255       # left leg, full height, touches the edges
    glyph[:, 30:40] = 255      # right leg, full height, touches the edges
    glyph[16:24, :] = 255      # crossbar

    border = np.concatenate([glyph[0, :], glyph[-1, :], glyph[:, 0], glyph[:, -1]])
    # Sanity: this glyph really does trip the old guess (border brighter than mean).
    assert border.mean() > glyph.mean()

    kept = normalize_char(glyph, assume_ink_on_black=True)      # pipeline default
    flipped = normalize_char(glyph, assume_ink_on_black=False)  # the old guess

    # The default must NOT reproduce the inverted image the old guess produced.
    assert np.abs(kept - flipped).mean() > 0.20


def test_storage_roundtrip_loses_nothing():
    """
    The core check.

    A training sample is normalize_char output saved as bytes, then scaled back
    to floats by train.py. A live sample is normalize_char output handed
    straight to the model. This proves the save and reload step in the middle
    does not move the numbers, so the model sees the same thing either way.
    """
    from src.config import PIXEL_MEAN, PIXEL_STD
    from src.fonts_dataset import available_fonts, render_char

    rng = np.random.default_rng(0)
    fonts = available_fonts()

    for i, char in enumerate("0123456789ABCXYZ"):
        raw = render_char(char, fonts[i % len(fonts)], 40, rng)

        live = normalize_char(raw)                                   # inference path
        stored = np.clip((live * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
        training = (stored.astype(np.float32) / 255.0 - PIXEL_MEAN) / PIXEL_STD

        assert np.abs(live - training).max() < 0.02   # quantization only


def test_normalizing_twice_changes_almost_nothing():
    """
    Running the function on its own output gives back nearly the same picture.

    This is the guard against slow drift. If a later change makes the crop box
    creep by a pixel each pass, this test catches it before the accuracy numbers
    stop matching what the camera sees.
    """
    from src.fonts_dataset import available_fonts, render_char

    rng = np.random.default_rng(1)
    fonts = available_fonts()

    diffs = []
    for i, char in enumerate("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"):
        raw = render_char(char, fonts[i % len(fonts)], 40, rng)
        once = normalize_char(raw)
        as_bytes = np.clip((once * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
        twice = normalize_char(as_bytes)
        diffs.append(np.abs(once - twice).mean())

    assert float(np.mean(diffs)) < 0.06
    assert float(np.max(diffs)) < 0.20


def test_crop_to_ink_removes_padding():
    img = np.zeros((60, 60), dtype=np.float32)
    img[20:40, 25:35] = 1.0
    cropped = crop_to_ink(img)
    assert cropped.shape == (20, 10)


def test_resize_keeps_aspect_ratio():
    """A tall thin shape stays tall and thin. Stretching a 1 makes it an 8."""
    tall = np.zeros((80, 20), dtype=np.float32)
    tall[:, 8:12] = 1.0
    out = resize_keep_shape(tall, INK_BOX)
    assert max(out.shape) == INK_BOX
    assert out.shape[0] > out.shape[1]


def test_center_by_mass_centers():
    img = np.zeros((10, 10), dtype=np.float32)
    img[0:3, 0:3] = 1.0
    out = center_by_mass(img, IMG_SIZE)
    from scipy import ndimage
    cy, cx = ndimage.center_of_mass(out)
    assert abs(cy - (IMG_SIZE - 1) / 2) < 1.0
    assert abs(cx - (IMG_SIZE - 1) / 2) < 1.0


def test_empty_crop_does_not_crash():
    """A blank crop returns a blank field instead of raising during a demo."""
    out = normalize_char(np.zeros((30, 30), dtype=np.uint8))
    assert out.shape == (IMG_SIZE, IMG_SIZE)
    assert not np.isnan(out).any()
