"""Approach A: colour segmentation followed by watershed splitting."""
from dataclasses import asdict, dataclass

import cv2
import numpy as np
from scipy import ndimage
from skimage.feature import peak_local_max
from skimage.segmentation import watershed


@dataclass
class Params:
    a_min: int = 150         # Lab a* (redness), 128 is neutral
    s_min: int = 80          # HSV saturation
    v_min: int = 50          # HSV value, rejects deep shadow
    hue_max: int = 12        # hue half-width around red, OpenCV range 0-179
    open_size: int = 3       # morphological opening, removes speckle
    close_size: int = 5      # morphological closing, fills highlights
    peak_distance: int = 9   # minimum spacing between apple centres, px
    min_area: int = 80       # smallest region kept, px

    def to_dict(self):
        return asdict(self)


def _kernel(size):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def segment(image, p):
    """Binary mask of apple-coloured pixels in a BGR image."""
    smooth = cv2.GaussianBlur(image, (5, 5), 0)
    hue, sat, val = cv2.split(cv2.cvtColor(smooth, cv2.COLOR_BGR2HSV))
    a = cv2.cvtColor(smooth, cv2.COLOR_BGR2LAB)[..., 1]
    red_hue = (hue <= p.hue_max) | (hue >= 179 - p.hue_max)
    mask = (red_hue & (a >= p.a_min) & (sat >= p.s_min) & (val >= p.v_min)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _kernel(p.open_size))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _kernel(p.close_size))
    # Glare leaves holes inside apples, which would split them apart.
    return ndimage.binary_fill_holes(mask).astype(np.uint8)


def split_touching(mask, p):
    """Label each apple, using distance-transform peaks to split clusters."""
    distance = cv2.GaussianBlur(cv2.distanceTransform(mask, cv2.DIST_L2, 5), (5, 5), 0)
    blobs, _ = ndimage.label(mask)
    peaks = peak_local_max(distance, min_distance=p.peak_distance, labels=blobs,
                           exclude_border=False)
    markers = np.zeros(mask.shape, np.int32)
    markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
    return watershed(-distance, markers, mask=mask.astype(bool))


def detect(image, p=Params()):
    """Return (N, 4) boxes, one per detected apple."""
    mask = segment(image, p)
    if not mask.any():
        return np.zeros((0, 4), np.float32)
    labels = split_touching(mask, p)
    ys, xs = np.nonzero(labels)
    ids = labels[ys, xs]
    order = np.argsort(ids, kind="stable")
    ys, xs, ids = ys[order], xs[order], ids[order]
    starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
    boxes = np.stack([
        np.minimum.reduceat(xs, starts), np.minimum.reduceat(ys, starts),
        np.maximum.reduceat(xs, starts) + 1, np.maximum.reduceat(ys, starts) + 1,
    ], axis=1)
    areas = np.diff(np.r_[starts, len(ids)])
    return boxes[areas >= p.min_area].astype(np.float32)
