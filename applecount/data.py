"""MinneApple loading and the train / validation / test split.

Every loader returns (image_path, boxes) pairs, with boxes as an (N, 4) array
of x1, y1, x2, y2 pixel coordinates.
"""
import json
from pathlib import Path

import cv2
import numpy as np

# Frames come from video, so neighbours look nearly identical. Validation holds
# out whole capture sequences to keep them out of the training set.
VAL_SEQUENCES = ("20150921_131453", "20150921_132245")


def boxes_from_mask(mask):
    """One box per non-zero instance id in a MinneApple mask."""
    boxes = []
    for i in np.unique(mask):
        if i == 0:
            continue
        ys, xs = np.nonzero(mask == i)
        x1, y1, x2, y2 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
        if x2 - x1 > 1 and y2 - y1 > 1:
            boxes.append((x1, y1, x2, y2))
    return np.array(boxes, dtype=np.float32).reshape(-1, 4)


def load_split(root, split):
    """Load 'train', 'val' or 'test' from a data directory (see README)."""
    root = Path(root)
    if split == "test":
        return _load_test(root)

    samples = []
    for path in sorted((root / "detection/train/images").glob("*.png")):
        is_val = path.name.startswith(VAL_SEQUENCES)
        if is_val != (split == "val"):
            continue
        mask = cv2.imread(str(root / "detection/train/masks" / path.name), cv2.IMREAD_UNCHANGED)
        samples.append((path, boxes_from_mask(mask)))
    return samples


def _load_test(root):
    gt = json.loads((root / "test_data/detection/ground_truth.json").read_text())
    boxes = {image["id"]: [] for image in gt["images"]}
    for a in gt["annotations"]:
        x, y, w, h = a["bbox"]
        boxes[a["image_id"]].append((x, y, x + w, y + h))
    return [
        (root / "detection/test/images" / image["filename"],
         np.array(boxes[image["id"]], dtype=np.float32).reshape(-1, 4))
        for image in gt["images"]
    ]
