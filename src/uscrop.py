"""Crop the ultrasound scan region out of a raw scanner screenshot.

Why this exists. ThyroidXL ships frames already cropped to the scan region
(uniformly 727x532 for 91% of patients, no chrome); Jiaxing ships whole-screen
captures with a black letterbox, a depth scale down one edge, a measurement
text panel and a body-marker icon.

Correction to an earlier version of this docstring: ThyroidXL's frames are NOT
tight nodule crops. Measured against its shipped masks the nodule is a median
4.6% of the frame, so the two cohorts differ in chrome, not in lesion framing. Both are then resized to a
square for the backbone. The hypothesis this module was built to test is that
the chrome, and the share of the frame it occupies, is why the pipeline sits at
chance on Jiaxing.

THE DESIGN IS DRIVEN BY THREE FAILURES, ALL FROM CUTTING TOO MUCH.

What we are trying to detect -- a hypoechoic nodule -- is DARK, and so are deep
tissue and acoustic shadow. Any rule of the form "this band lacks texture, drop
it" preferentially deletes pathology. In development:

  1. Scoring ROWS by mid-grey fraction cut an entire nodule off a test frame,
     keeping only the bright superficial band.
  2. Scoring COLUMNS the same way ate a calipered hypoechoic nodule that sat
     near the left edge.
  3. Treating any solid-bright line as the screenshot's border rule peeled 25%
     off each side of a BRIGHT frame, where interior columns legitimately
     exceed 97% lit, cutting a nodule in half.

So the rule is not "find the textured region". It is "peel known chrome off the
edges, conservatively, with a cap":

  * trim inward from the four edges only, never the interior, so a dark lesion
    in the middle of the frame can never be removed;
  * a few pixels of solid-bright border rule may go, but only within
    `frame_px` of the edge, which is what failure 3 requires;
  * then near-black letterbox may go, up to `max_trim` of the dimension;
  * stop at the first line that is neither.

The bottom text panel and the body-marker icon survive wherever they sit over
lit anatomy. That is deliberate: removing them is not worth the risk of
removing a nodule.

MEASURED EFFECT, 500 random Jiaxing frames: median 94.9% of the frame is kept,
mean 90.8%, and the crop removes more than 20% on only 10.6% of frames while
removing less than 5% on 49.8%. In other words there is far less chrome on
these frames than the two worst examples suggest, which bounds in advance how
much this can possibly explain.
"""

from __future__ import annotations

import numpy as np
from PIL import Image


def _peel(frac_lit: np.ndarray, dark_frac: float, solid_frac: float,
          frame_px: int, max_trim: float) -> tuple[int, int]:
    """Walk in from both ends over chrome. Returns (lo, hi)."""
    n = len(frac_lit)
    cap = int(n * max_trim)

    lo, hi = 0, n
    while lo < frame_px and frac_lit[lo] > solid_frac:
        lo += 1
    while hi > n - frame_px and frac_lit[hi - 1] > solid_frac:
        hi -= 1

    while lo < cap and frac_lit[lo] < dark_frac:
        lo += 1
    while hi > n - cap and frac_lit[hi - 1] < dark_frac:
        hi -= 1

    # A crop that would discard half the axis is a detection failure, not a
    # tight crop. Fall back to the whole axis.
    return (lo, hi) if hi - lo >= n // 2 else (0, n)


def scan_box(gray: np.ndarray, lit: int = 16, dark_frac: float = 0.15,
             solid_frac: float = 0.97, frame_px: int = 4,
             max_trim: float = 0.25) -> tuple[int, int, int, int]:
    """(top, bottom, left, right) of the scan region in a greyscale array."""
    on = gray > lit
    top, bottom = _peel(on.mean(axis=1), dark_frac, solid_frac, frame_px, max_trim)
    left, right = _peel(on.mean(axis=0), dark_frac, solid_frac, frame_px, max_trim)
    return top, bottom, left, right


def crop_image(im: Image.Image) -> Image.Image:
    """Crop a PIL image to its scan region. Mode is preserved."""
    gray = np.asarray(im.convert("L"))
    top, bottom, left, right = scan_box(gray)
    return im.crop((left, top, right, bottom))


def kept_fraction(im: Image.Image) -> float:
    """Share of the frame the crop would keep, for auditing."""
    gray = np.asarray(im.convert("L"))
    top, bottom, left, right = scan_box(gray)
    return ((bottom - top) * (right - left)) / (gray.shape[0] * gray.shape[1])
