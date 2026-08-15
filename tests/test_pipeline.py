"""
Tests for the cutting step and for the EMNIST orientation fix.

Run:
    python -m pytest tests/ -v
"""

import csv

import cv2
import numpy as np
import pytest

from src.config import CLASSES, NUM_CLASSES, PLATES
from src.emnist_loader import (
    BYCLASS_ORDER, assert_orientation, balance_classes, class_counts,
    filter_to_plate_classes, split,
)
from src.generate_plates import draw_plate, find_font, random_plate_text
from src.segment import (
    CharBox, dominant_row_band, equal_column_split, find_boxes, locate_plate,
    segment_plate, to_binary,
)


# ---------------------------------------------------------------------------
# Plate generation
# ---------------------------------------------------------------------------
def test_plate_text_matches_layout():
    text = random_plate_text("LLLDDD")
    assert len(text) == 6
    assert text[:3].isalpha() and text[3:].isdigit()


def test_drawn_plate_has_ink():
    font = find_font(96)
    img = np.asarray(draw_plate("ABC123", font))
    assert img.min() < 60      # there is black ink
    assert img.max() > 200     # there is white background


# ---------------------------------------------------------------------------
# Cutting
# ---------------------------------------------------------------------------
def test_binary_puts_ink_in_white():
    font = find_font(96)
    img = np.asarray(draw_plate("ABC123", font))
    binary = to_binary(img)
    assert set(np.unique(binary)).issubset({0, 255})
    assert binary.mean() < 127   # ink is the minority, as it should be


@pytest.mark.parametrize("text", ["ABC123", "XY7788", "MNO456"])
def test_cutting_finds_every_character(text):
    """The blob count matches the character count on a clean plate."""
    font = find_font(96)
    img = np.asarray(draw_plate(text, font))
    result = segment_plate(img)
    assert len(result.boxes) == len(text)


def test_boxes_come_back_left_to_right():
    font = find_font(96)
    img = np.asarray(draw_plate("ABC123", font))
    result = segment_plate(img)
    xs = [b.x for b in result.boxes]
    assert xs == sorted(xs)


def test_fallback_produces_the_expected_count():
    """When blob finding misses, equal columns still returns something to score."""
    binary = np.zeros((110, 520), dtype=np.uint8)
    binary[20:90, 40:480] = 255   # one solid bar, no separate characters
    boxes = equal_column_split(binary, 6)
    assert len(boxes) == 6
    assert all(b.w > 0 and b.h > 0 for b in boxes)


def test_border_blob_is_dropped():
    """A plate frame is wider than 40% of the plate and must not be read."""
    binary = np.zeros((110, 520), dtype=np.uint8)
    cv2.rectangle(binary, (2, 2), (517, 107), 255, 3)   # the frame
    binary[30:80, 100:130] = 255                        # one real character
    boxes = find_boxes(binary)
    assert len(boxes) == 1


def test_row_align_drops_off_row_text():
    """
    Text above or below the main character row is dropped.

    Real plates carry the state name on top and a slogan or dealer frame on the
    bottom. Those sit on different rows from the plate characters, and the row
    filter must keep only the main row so they are not read as letters.
    """
    binary = np.zeros((150, 400), dtype=np.uint8)
    for x0 in (30, 110, 190):
        binary[25:100, x0:x0 + 40] = 255      # the character row (tall)
    for x0 in (60, 150):
        binary[104:150, x0:x0 + 40] = 255     # a slogan below (still passes height)

    with_align = find_boxes(binary, row_align=True)
    without = find_boxes(binary, row_align=False)
    assert len(with_align) == 3               # only the main row survives
    assert len(without) > len(with_align)     # the slogan blobs were there to drop


def test_row_align_keeps_a_single_clean_row():
    """A plain generated plate is one row, so the filter changes nothing."""
    binary = np.zeros((110, 520), dtype=np.uint8)
    for x0 in (40, 120, 200, 280, 360, 440):
        binary[25:85, x0:x0 + 40] = 255
    assert len(find_boxes(binary, row_align=True)) == 6


def test_row_band_needs_two_tall_blobs():
    """With fewer than two blobs there is no row to define, so it backs off."""
    binary = np.zeros((110, 520), dtype=np.uint8)
    binary[30:80, 100:130] = 255
    assert dominant_row_band(find_boxes(binary, row_align=False)) is None


def test_row_band_picks_the_wider_cluster_when_split():
    """
    When glare splits the plate into two vertical clusters, the band follows the
    character row (the one that spans the most width), not the glare cluster.
    """
    main = [CharBox(x, 40, 30, 60) for x in (10, 60, 110, 160, 210)]
    glare = [CharBox(x, 150, 30, 55) for x in (100, 150)]
    band = dominant_row_band(main + glare)
    assert band is not None
    top, bottom = band
    assert top < 60 and bottom < 120        # centred on the main row, not the glare


# ---------------------------------------------------------------------------
# Robust binarization options
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("opts", [
    {},
    {"adaptive": True},
    {"flatten": True},
    {"clahe": True},
    {"suppress_specular": True},
    {"adaptive": True, "flatten": True, "clahe": True, "suppress_specular": True},
])
def test_to_binary_options_produce_valid_binary(opts):
    """Every preprocessing combination returns a clean 0/255 image, same size."""
    font = find_font(96)
    img = np.asarray(draw_plate("ABC123", font))
    binary = to_binary(img, **opts)
    assert binary.shape == img.shape
    assert set(np.unique(binary)).issubset({0, 255})


def test_robust_mode_still_cuts_a_clean_plate():
    """The shipped robust profile (adaptive + glare suppression) must not break
    a plain generated plate."""
    font = find_font(96)
    img = np.asarray(draw_plate("ABC123", font))
    seg = segment_plate(img, adaptive=True, suppress_specular=True)
    assert len(seg.boxes) == 6


def test_robust_bundle_beats_otsu_under_glare():
    """
    A saturated glare band merges the letters under global Otsu, so it finds too
    few characters. Adaptive plus glare suppression recovers all of them. This is
    the fix for the DRKBLCK capture in the real-world findings.

    This exercises to_binary, not the plate typeface, so it renders on a fixed
    bundled font (DejaVu Sans Bold) rather than find_font(). That keeps the glare
    fixture stable and independent of which display font generate_plates uses,
    since a very condensed plate font packs the letters together and changes the
    blob count for reasons unrelated to binarization.
    """
    from pathlib import Path

    import matplotlib
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.truetype(
        str(Path(matplotlib.__file__).parent / "mpl-data" / "fonts" / "ttf" / "DejaVuSans-Bold.ttf"),
        66,
    )
    img = Image.new("L", (560, 130), 0)                 # black background
    ImageDraw.Draw(img).text((55, 28), "DRKBLCK", font=font, fill=255)  # white text
    arr = np.asarray(img).astype(np.float32)
    arr[45:80, :] = np.clip(arr[45:80, :] + 150, 0, 255)   # a bright glare band
    arr = arr.astype(np.uint8)

    otsu = find_boxes(to_binary(arr))
    robust = find_boxes(to_binary(arr, adaptive=True, suppress_specular=True))
    assert len(robust) == 7
    assert len(otsu) < 7


# ---------------------------------------------------------------------------
# Plate localization
# ---------------------------------------------------------------------------
def _plate_in_clutter():
    """A clean plate row centred in a big crop, with 'finger' bars on the sides."""
    scene = np.full((260, 900), 128, dtype=np.uint8)        # mid-grey background
    plate = np.asarray(draw_plate("ABC123", find_font(96)))  # black text on white
    ph, pw = plate.shape
    y0, x0 = (260 - ph) // 2, (900 - pw) // 2
    scene[y0:y0 + ph, x0:x0 + pw] = plate                   # white plate in the centre
    scene[10:250, 20:110] = 80                              # darker 'finger' bars,
    scene[10:250, 800:880] = 80                             # tall but with no characters
    return scene, (x0, y0, pw, ph)


def test_locate_plate_finds_the_centre_row():
    gray, (x0, y0, pw, ph) = _plate_in_clutter()
    rect = locate_plate(gray)
    assert rect is not None
    x, y, w, h = rect
    cx = x + w / 2
    assert abs(cx - (x0 + pw / 2)) < pw * 0.5     # centred on the plate, not the sides


def test_locate_masks_out_the_clutter():
    """With locate on, the read finds the 6 plate characters, not the finger blobs."""
    gray, _ = _plate_in_clutter()
    with_locate = segment_plate(gray, locate=True)
    without = segment_plate(gray, locate=False)
    assert len(with_locate.boxes) == 6          # clean read of just the plate
    assert with_locate.plate_rect is not None
    assert len(without.boxes) != 6              # without locating, the clutter breaks it


def test_locate_returns_none_without_enough_characters():
    """Too few blobs to be sure there's a plate, so it backs off (caller uses all)."""
    gray = np.zeros((200, 800), dtype=np.uint8)
    gray[80:140, 100:140] = 255
    gray[80:140, 200:240] = 255
    assert locate_plate(gray) is None


# ---------------------------------------------------------------------------
# EMNIST handling
# ---------------------------------------------------------------------------
def test_lowercase_folds_into_capitals():
    """A lowercase a and a capital A both become class index for A."""
    images = np.zeros((4, 28, 28), dtype=np.uint8)
    labels = np.array([
        BYCLASS_ORDER.index("A"),
        BYCLASS_ORDER.index("a"),
        BYCLASS_ORDER.index("7"),
        BYCLASS_ORDER.index("z"),
    ], dtype=np.uint8)

    _, mapped = filter_to_plate_classes(images, labels, fold_lowercase=True)
    assert list(mapped) == [CLASSES.index("A"), CLASSES.index("A"),
                            CLASSES.index("7"), CLASSES.index("Z")]


def test_lowercase_can_be_dropped_instead():
    images = np.zeros((3, 28, 28), dtype=np.uint8)
    labels = np.array([BYCLASS_ORDER.index("A"), BYCLASS_ORDER.index("a"),
                       BYCLASS_ORDER.index("7")], dtype=np.uint8)
    kept, mapped = filter_to_plate_classes(images, labels, fold_lowercase=False)
    assert len(mapped) == 2


def test_balancing_evens_out_the_classes():
    """After balancing, no class has more than a few more samples than another."""
    rng = np.random.default_rng(0)
    labels = np.concatenate([
        np.full(500, CLASSES.index("E")),
        np.full(20, CLASSES.index("Q")),
        np.full(120, CLASSES.index("7")),
    ]).astype(np.int64)
    images = rng.integers(0, 255, (len(labels), 28, 28), dtype=np.uint8)

    _, balanced = balance_classes(images, labels, seed=0)
    counts = [c for c in np.bincount(balanced, minlength=NUM_CLASSES) if c > 0]
    assert max(counts) == min(counts)


def test_split_is_the_same_every_run():
    """A fixed seed means 2 runs give the same split, so results compare."""
    images = np.arange(1000 * 4).reshape(1000, 2, 2).astype(np.uint8)
    labels = np.arange(1000) % NUM_CLASSES

    a = split(images, labels, seed=42)
    b = split(images, labels, seed=42)
    for (ax, ay), (bx, by) in zip(a, b):
        assert np.array_equal(ax, bx)
        assert np.array_equal(ay, by)


def test_orientation_check_catches_sideways_images():
    """
    Feed the checker deliberately sideways images and make sure it complains.

    This proves the guard works, so problem 1 in emnist_loader cannot come back
    quietly.
    """
    upright = np.zeros((60, 28, 28), dtype=np.uint8)
    upright[:, 4:24, 12:16] = 255           # a vertical bar, like a 1
    labels = np.full(60, BYCLASS_ORDER.index("1"), dtype=np.uint8)

    assert_orientation(upright, labels)     # should not raise

    sideways = np.transpose(upright, (0, 2, 1))
    with pytest.raises(AssertionError):
        assert_orientation(sideways, labels)


# ---------------------------------------------------------------------------
# End to end
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not (PLATES / "labels.csv").exists(),
                    reason="run python -m src.generate_plates first")
def test_manifest_matches_the_files_on_disk():
    rows = list(csv.DictReader(open(PLATES / "labels.csv")))
    assert len(rows) > 0
    for row in rows[:25]:
        assert (PLATES / row["file"]).exists()
        assert len(row["text"]) > 0
