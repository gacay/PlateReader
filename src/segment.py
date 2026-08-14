"""
Stages 3 and 4: turn a plate picture into a list of character crops.

Stage 3 makes the picture black and white so the characters stand out.
Stage 4 finds each character as a separate blob and puts the blobs in reading
order.

A mistake here is not a model mistake. If a 6 character plate comes back as 5
crops, no amount of retraining fixes it, so evaluate.py counts these
separately from day one.
"""

from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np


@dataclass
class CharBox:
    """One character found on the plate, in pixel coordinates."""
    x: int
    y: int
    w: int
    h: int

    @property
    def area(self) -> int:
        return self.w * self.h

    def crop(self, img: np.ndarray) -> np.ndarray:
        return img[self.y:self.y + self.h, self.x:self.x + self.w]


@dataclass
class SegmentResult:
    """Everything stage 4 produces, including the debug images."""
    boxes: List[CharBox]
    crops: List[np.ndarray]
    binary: np.ndarray
    used_fallback: bool = False
    row_band: Optional[tuple] = None   # (top, bottom) of the character row, for debug
    plate_rect: Optional[tuple] = None  # (x, y, w, h) of the located plate, for debug


def _flatten_illumination(gray: np.ndarray) -> np.ndarray:
    """
    Remove slow changes in brightness across the image (flat-field correction).

    A gradient background or a sun spot means one part of the plate is much
    brighter than another, and a single threshold cannot serve both. We estimate
    the slow-varying background with a large blur and divide it out, which keeps
    the sharp strokes and flattens everything else. Works for dark-on-light and
    light-on-dark alike, since it is a ratio, not a subtraction of one polarity.
    """
    h, w = gray.shape
    k = max(3, min(h, w) // 3)
    k += 1 - (k % 2)                       # make the kernel odd
    background = cv2.GaussianBlur(gray, (k, k), 0)
    norm = (gray.astype(np.float32) + 1.0) / (background.astype(np.float32) + 1.0)
    return cv2.normalize(norm, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def _suppress_specular(gray: np.ndarray, sat: int = 250,
                       min_frac: float = 0.12) -> np.ndarray:
    """
    Neutralise big glare blobs without erasing bright text.

    A sun spot is a large, nearly-white patch; a bright character stroke is thin.
    So we find the near-saturated regions, and only flatten the ones whose
    smaller side is a real fraction of the image (fat blobs = glare). Thin bright
    strokes are left alone.
    """
    mask = (gray >= sat).astype(np.uint8)
    if int(mask.sum()) < 10:
        return gray
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    h, w = gray.shape
    out = gray.copy()
    fill = int(np.median(gray))
    for i in range(1, n):
        _, _, bw, bh, _ = stats[i]
        if min(bw, bh) >= min_frac * min(h, w):
            out[labels == i] = fill
    return out


def to_binary(gray: np.ndarray, adaptive: bool = False,
              flatten: bool = False, clahe: bool = False,
              suppress_specular: bool = False) -> np.ndarray:
    """
    Stage 3. Optionally even out the lighting, then threshold, then make ink white.

    Otsu picks one cutoff for the whole image and works well on even lighting,
    which is what an uploaded file usually has. The adaptive method picks a cutoff
    per small region and handles patchy light. The three preprocessing options
    make binarization robust to real-world capture and are the fixes for the
    glare, gradient, and colour failures in the real-world findings:

    - flatten: divide out a slow background gradient or sun spot.
    - clahe: equalise local contrast so one bright patch stops dominating.
    - suppress_specular: neutralise large glare blobs before thresholding.

    Defaults are all off, so files and the generated-plate tests behave exactly
    as before. The webcam turns them on together (its "robust" mode).
    """
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)

    if suppress_specular:
        gray = _suppress_specular(gray)
    if flatten:
        gray = _flatten_illumination(gray)
    if clahe:
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)

    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    if adaptive:
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 21, 10
        )
    else:
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # If most of the image came out white, the polarity guess was backwards.
    if binary.mean() > 127:
        binary = 255 - binary

    # Close 1 pixel gaps so a character broken by compression stays one blob.
    kernel = np.ones((2, 2), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    return binary


def dominant_row_band(boxes: List[CharBox],
                      height_frac: float = 0.6,
                      pad_frac: float = 0.15):
    """
    Find the vertical band the main character row sits in.

    Real plate characters are the tallest blobs and share a top and a bottom.
    The state name, registration stickers, and the dealer-frame slogan sit on
    other rows, above or below. We seed the band on the tallest blobs (anything
    at least `height_frac` of the tallest), then take the median top and bottom,
    so one merged outlier can't throw it off. `pad_frac` gives a little slack so
    a slightly shorter character is not clipped.

    Returns (top, bottom) in pixels, or None when there are too few blobs to be
    confident there even is a single dominant row.
    """
    if len(boxes) < 2:
        return None
    h_max = max(b.h for b in boxes)
    tall = [b for b in boxes if b.h >= height_frac * h_max]
    if len(tall) < 2:
        return None
    # A sun spot can split the plate into two vertical clusters of blobs. Keep
    # the cluster that covers the most width (the real character row) so the band
    # doesn't land in the glare gap.
    tall = _dominant_vertical_cluster(tall)
    top = float(np.median([b.y for b in tall]))
    bottom = float(np.median([b.y + b.h for b in tall]))
    pad = pad_frac * (bottom - top)
    return top - pad, bottom + pad


def _dominant_vertical_cluster(tall: List[CharBox]) -> List[CharBox]:
    """
    Split the tall blobs into vertical clusters and return the widest one.

    Blobs are grouped by vertical center; a gap larger than the median blob
    height starts a new group. When glare divides the plate, the character row is
    the group that spans the most horizontal width.
    """
    ordered = sorted(tall, key=lambda b: b.y + b.h / 2.0)
    med_h = float(np.median([b.h for b in ordered]))
    groups = [[ordered[0]]]
    for prev, cur in zip(ordered, ordered[1:]):
        gap = (cur.y + cur.h / 2.0) - (prev.y + prev.h / 2.0)
        if gap > med_h:
            groups.append([])
        groups[-1].append(cur)

    def coverage(group):
        return max(b.x + b.w for b in group) - min(b.x for b in group)

    return max(groups, key=coverage)


def find_boxes(binary: np.ndarray,
               min_height_frac: float = 0.30,
               max_height_frac: float = 0.98,
               max_width_frac: float = 0.40,
               min_pixels: int = 40,
               row_align: bool = True) -> List[CharBox]:
    """
    Stage 4. Label the blobs, throw away the junk, and sort left to right.

    Raw blobs include bolt holes, dirt, the plate frame, and the dot inside a
    letter. The filters below are stated as fractions of the plate size so they
    work on a 520 pixel wide render and on a webcam frame without retuning.

    When `row_align` is on (the default), a final step keeps only blobs that sit
    in the dominant character row. This is what stops the state name at the top
    and the slogan at the bottom of a real plate from being read as characters.
    On a plain generated plate every blob is already on one row, so the step
    keeps them all and changes nothing.
    """
    h, w = binary.shape
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)

    boxes: List[CharBox] = []
    for i in range(1, count):  # label 0 is the background
        x, y, bw, bh, area = stats[i]
        if bh < min_height_frac * h or bh > max_height_frac * h:
            continue
        if bw > max_width_frac * w:
            continue          # almost always the plate border
        if area < min_pixels:
            continue          # speckle
        boxes.append(CharBox(int(x), int(y), int(bw), int(bh)))

    # Keep only the blobs on the main character row, dropping the state name
    # above and the slogan below. Seeded on the tallest blobs, so a stray tall
    # frame character does not define the row on its own.
    if row_align:
        band = dominant_row_band(boxes)
        if band is not None:
            top, bottom = band
            boxes = [b for b in boxes if top <= b.y + b.h / 2.0 <= bottom]

    boxes.sort(key=lambda b: b.x)
    return merge_overlapping(boxes)


def merge_overlapping(boxes: List[CharBox], overlap: float = 0.5) -> List[CharBox]:
    """
    Join boxes that sit on top of each other horizontally.

    This catches a character that came apart into 2 blobs, such as a cracked
    stroke or the two halves of a percent sign. Boxes are already sorted by x.
    """
    if not boxes:
        return boxes

    merged = [boxes[0]]
    for box in boxes[1:]:
        last = merged[-1]
        left = max(last.x, box.x)
        right = min(last.x + last.w, box.x + box.w)
        shared = max(0, right - left)
        if shared > overlap * min(last.w, box.w):
            x0 = min(last.x, box.x)
            y0 = min(last.y, box.y)
            x1 = max(last.x + last.w, box.x + box.w)
            y1 = max(last.y + last.h, box.y + box.h)
            merged[-1] = CharBox(x0, y0, x1 - x0, y1 - y0)
        else:
            merged.append(box)
    return merged


def equal_column_split(binary: np.ndarray, n: int) -> List[CharBox]:
    """
    Fallback: slice the ink region into n equal columns.

    This is worse than blob finding and we mark any read that used it. It
    exists so a plate whose characters touch still produces something to score
    instead of crashing the demo.
    """
    cols = np.where(binary.max(axis=0) > 0)[0]
    rows = np.where(binary.max(axis=1) > 0)[0]
    if len(cols) == 0 or len(rows) == 0 or n <= 0:
        return []

    x0, x1 = int(cols[0]), int(cols[-1])
    y0, y1 = int(rows[0]), int(rows[-1])
    width = (x1 - x0 + 1) / n
    return [
        CharBox(int(x0 + i * width), y0, max(1, int(width)), y1 - y0 + 1)
        for i in range(n)
    ]


def locate_plate(gray: np.ndarray) -> Optional[tuple]:
    """
    Find the plate rectangle inside a larger crop, before reading any characters.

    On a hand-held webcam the guide box is much bigger than the plate, so it also
    contains fingers, the phone bezel, and the room. Reading straight away fires
    boxes all over that clutter. Instead we first find where the plate is: the
    characters are a horizontal line of similar-sized, upright blobs, and the
    clutter is not. We keep only character-shaped blobs, group them into
    horizontal lines, take the line that spans the most width, drop height
    outliers (a finger tip) and blobs separated by a big gap (a hand to the
    side), and return the bounding box of what's left.

    Returns (x, y, w, h) in the crop's own pixels, or None when it isn't
    confident there's a plate. On None, the caller just reads the whole crop as
    before, so this never makes things worse, only better when it fires.
    """
    h, w = gray.shape
    binary = to_binary(gray, adaptive=True, suppress_specular=True)
    count, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)

    cand = []
    for i in range(1, count):
        x, y, bw, bh, area = stats[i]
        if not (0.20 * h <= bh <= 0.85 * h):   # character height, drops full-height fingers
            continue
        if bw > 0.22 * w:                       # too wide to be a character
            continue
        if area < 0.22 * bw * bh:               # hollow / speckle
            continue
        if bw / max(bh, 1) > 1.3:               # characters are not wide
            continue
        cand.append((int(x), int(y), int(bw), int(bh)))

    if len(cand) < 4:
        return None

    # Group into horizontal lines by vertical center.
    cand.sort(key=lambda c: c[1] + c[3] / 2)
    med_h = float(np.median([c[3] for c in cand]))
    lines = [[cand[0]]]
    for prev, cur in zip(cand, cand[1:]):
        if (cur[1] + cur[3] / 2) - (prev[1] + prev[3] / 2) > 0.6 * med_h:
            lines.append([])
        lines[-1].append(cur)

    def width_span(group):
        return max(b[0] + b[2] for b in group) - min(b[0] for b in group)

    line = max(lines, key=lambda g: width_span(g) * len(g))

    # Keep blobs close to the line's median height (drops a stray tall finger).
    line_h = float(np.median([c[3] for c in line]))
    line = [c for c in line if 0.6 * line_h <= c[3] <= 1.6 * line_h]
    if len(line) < 4:
        return None

    # Trim to the densest run: cut where a horizontal gap is much wider than a
    # normal character spacing (a hand sitting off to the side).
    line.sort(key=lambda c: c[0])
    med_w = float(np.median([c[2] for c in line]))
    runs = [[line[0]]]
    for prev, cur in zip(line, line[1:]):
        if cur[0] - (prev[0] + prev[2]) > 2.2 * med_w:
            runs.append([])
        runs[-1].append(cur)
    run = max(runs, key=len)

    x0 = min(c[0] for c in run)
    x1 = max(c[0] + c[2] for c in run)
    if len(run) < 4 or (x1 - x0) < 0.25 * w:
        return None
    y0 = min(c[1] for c in run)
    y1 = max(c[1] + c[3] for c in run)

    mx, my = int(0.03 * w), int(0.18 * (y1 - y0))
    x, y = max(0, x0 - mx), max(0, y0 - my)
    return (x, y, min(w, x1 + mx) - x, min(h, y1 + my) - y)


def segment_plate(gray: np.ndarray,
                  expected: Optional[int] = None,
                  adaptive: bool = False,
                  flatten: bool = False,
                  clahe: bool = False,
                  suppress_specular: bool = False,
                  locate: bool = False) -> SegmentResult:
    """
    Run stages 3 and 4 together.

    If `expected` is given and the blob count does not match it, we retry with
    the adaptive threshold, and only then fall back to equal columns. The
    preprocessing options (flatten, clahe, suppress_specular) pass straight
    through to to_binary; the webcam turns them on for real-world captures.

    When `locate` is on, we first find the plate rectangle (locate_plate) and
    mask the binary to it, so character finding never sees the fingers, bezel, or
    background around a hand-held plate. If no plate is found, we read the whole
    crop as before.
    """
    prep = dict(flatten=flatten, clahe=clahe, suppress_specular=suppress_specular)
    plate_rect = locate_plate(gray) if locate else None

    # When a plate is located, work on just that crop so the threshold adapts to
    # the plate, not the whole cluttered scene. Everything is offset back to the
    # full crop's coordinates at the end.
    if plate_rect is not None:
        px, py, pw, ph = plate_rect
        work, ox, oy = gray[py:py + ph, px:px + pw], px, py
    else:
        work, ox, oy = gray, 0, 0

    def binarize(force_adaptive=False):
        return to_binary(work, adaptive=adaptive or force_adaptive, **prep)

    binary_work = binarize()
    boxes = find_boxes(binary_work)
    used_fallback = False

    if expected is not None and len(boxes) != expected and not adaptive:
        retry = binarize(force_adaptive=True)
        retry_boxes = find_boxes(retry)
        if len(retry_boxes) == expected:
            binary_work, boxes = retry, retry_boxes

    if expected is not None and len(boxes) != expected:
        boxes = equal_column_split(binary_work, expected)
        used_fallback = True

    # Offset boxes back to the full crop's coordinates so overlays line up.
    if (ox, oy) != (0, 0):
        boxes = [CharBox(b.x + ox, b.y + oy, b.w, b.h) for b in boxes]

    # The band the kept characters occupy, exposed for the debug overlay.
    row_band = dominant_row_band(boxes)

    # Rebuild a full-size binary with the plate crop in place, for the debug view.
    binary = np.zeros_like(gray)
    binary[oy:oy + binary_work.shape[0], ox:ox + binary_work.shape[1]] = binary_work
    crops = [b.crop(binary) for b in boxes]
    return SegmentResult(boxes=boxes, crops=crops, binary=binary,
                         used_fallback=used_fallback, row_band=row_band,
                         plate_rect=plate_rect)


def draw_boxes(gray: np.ndarray, boxes: List[CharBox],
               labels: Optional[List[str]] = None) -> np.ndarray:
    """Draw the found boxes on a copy of the picture, for the debug view."""
    canvas = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR) if gray.ndim == 2 else gray.copy()
    for i, box in enumerate(boxes):
        cv2.rectangle(canvas, (box.x, box.y), (box.x + box.w, box.y + box.h), (0, 200, 0), 2)
        if labels and i < len(labels):
            cv2.putText(canvas, labels[i], (box.x, max(14, box.y - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 2)
    return canvas
