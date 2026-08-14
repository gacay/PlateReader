"""
Stage 5: size and center a single character.

This is the most important file in the repository. Training images and live
camera images must go through exactly the same steps, or the model will score
well in validation and fall apart on real pictures. Both paths import this
module. Neither path is allowed to have its own copy.

Input:  a 2D numpy array, white ink on a black background, any size.
Output: a 28 by 28 float array scaled the way the model expects.

The steps match the MNIST preparation described by LeCun: fit the ink into a
20 by 20 box, keep the aspect ratio, then center by center of mass in a
28 by 28 field.
"""

import numpy as np
from scipy import ndimage

from .config import IMG_SIZE, INK_BOX, PIXEL_MEAN, PIXEL_STD


def to_ink_on_black(gray: np.ndarray) -> np.ndarray:
    """
    Make sure the ink is bright and the background is dark.

    EMNIST stores characters as white on black. A photo of a plate is usually
    dark ink on a light background, so it needs inverting. We decide by looking
    at the border pixels: if the edge of the crop is brighter than the middle,
    the image is the wrong way round.
    """
    gray = gray.astype(np.float32)
    if gray.max() > gray.min():
        border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
        if border.mean() > gray.mean():
            gray = gray.max() - gray
    return gray


INK_EDGE = 0.30  # a row counts as ink if it reaches 30% of the brightest pixel


def crop_to_ink(img: np.ndarray, threshold: float = None) -> np.ndarray:
    """
    Drop the empty rows and columns around the character.

    Without this step a character that happens to sit in a large blank crop
    would be shrunk far more than one in a tight crop, and the model would see
    two very different pictures of the same letter.

    The default threshold is 30% of the brightest pixel. Resizing leaves a soft
    edge around the strokes, and counting that edge as ink would make the box 1
    pixel wider each time the function ran. Ignoring it means running this on an
    already normalized image gives back very nearly the same image.
    """
    if threshold is None:
        threshold = INK_EDGE * float(img.max()) if img.size else 0.0
    rows = np.where(img.max(axis=1) > threshold)[0]
    cols = np.where(img.max(axis=0) > threshold)[0]
    if len(rows) == 0 or len(cols) == 0:
        return img  # nothing found, hand back what we were given
    return img[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]


def resize_keep_shape(img: np.ndarray, box: int = INK_BOX) -> np.ndarray:
    """
    Scale the longer side down to `box` pixels and keep the proportions.

    Stretching a 1 into a square would make it look like an 8 to the model, so
    the aspect ratio is preserved and the short side is whatever it works out
    to be.
    """
    h, w = img.shape
    if h == 0 or w == 0:
        return np.zeros((box, box), dtype=np.float32)
    scale = box / max(h, w)
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))
    # ndimage.zoom takes a factor per axis, not a target size
    out = ndimage.zoom(img, (new_h / h, new_w / w), order=1)
    return out.astype(np.float32)


def center_by_mass(img: np.ndarray, size: int = IMG_SIZE) -> np.ndarray:
    """
    Paste the character into a `size` by `size` black field and shift it so the
    center of mass lands in the middle.

    Center of mass beats center of bounding box here. A J has most of its ink
    on the left, and centering by the box would place it differently than
    EMNIST does.
    """
    field = np.zeros((size, size), dtype=np.float32)
    h, w = img.shape
    h, w = min(h, size), min(w, size)
    top = (size - h) // 2
    left = (size - w) // 2
    field[top:top + h, left:left + w] = img[:h, :w]

    total = field.sum()
    if total <= 0:
        return field

    cy, cx = ndimage.center_of_mass(field)
    shift_y = (size - 1) / 2.0 - cy
    shift_x = (size - 1) / 2.0 - cx
    field = ndimage.shift(field, (shift_y, shift_x), order=1, mode="constant", cval=0.0)
    return field


def normalize_char(gray: np.ndarray) -> np.ndarray:
    """
    Run the full stage 5 pipeline on one character crop.

    Returns a 28 by 28 float32 array with values roughly between -1 and 1.
    This is the only function the rest of the codebase should call.
    """
    img = to_ink_on_black(np.asarray(gray))

    # Scale to 0..1 before the geometry work so the threshold in crop_to_ink
    # means the same thing for an 8-bit photo and a float tensor.
    if img.max() > 1.0:
        img = img / 255.0

    # A small floor removes camera speckle that would otherwise widen the crop.
    #
    # The floor is a share of the brightest pixel, not a fixed number, so a dim
    # crop is not wiped out. It is deliberately low. A higher floor eats the
    # soft edge left by resizing, which moves the crop box by a pixel and makes
    # the function give a slightly different answer every time it is applied.
    # That would break the guarantee this file exists to provide.
    if img.max() > 0:
        img = np.where(img < 0.10 * img.max(), 0.0, img)

    img = crop_to_ink(img)
    img = resize_keep_shape(img, INK_BOX)
    img = center_by_mass(img, IMG_SIZE)

    img = np.clip(img, 0.0, 1.0)
    img = (img - PIXEL_MEAN) / PIXEL_STD
    return img.astype(np.float32)


def batch_normalize(chars) -> np.ndarray:
    """Run normalize_char over a list of crops and stack the results."""
    if len(chars) == 0:
        return np.zeros((0, IMG_SIZE, IMG_SIZE), dtype=np.float32)
    return np.stack([normalize_char(c) for c in chars])
