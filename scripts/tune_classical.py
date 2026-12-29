"""Random search over the classical pipeline's parameters (train split only)."""
import argparse
import json
import random
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from applecount.classical import Params, detect          # noqa: E402
from applecount.data import load_split                   # noqa: E402
from applecount.metrics import counting_scores, detection_scores  # noqa: E402

SPACE = {
    "a_min": [125, 130, 135, 140, 145, 150, 155, 160],
    "s_min": [20, 30, 40, 60, 80, 100, 120],
    "v_min": [20, 40, 60, 80],
    "hue_max": [6, 9, 12, 16, 20],
    "open_size": [1, 3, 5],
    "close_size": [1, 3, 5, 7],
    "peak_distance": [5, 7, 9, 12, 15],
    "min_area": [60, 100, 150, 220, 300, 400, 500],
}
_images = []


def _load(samples):
    cv2.setNumThreads(1)
    _images.extend((cv2.imread(str(path)), boxes) for path, boxes in samples)


def evaluate(params):
    preds = [detect(image, params) for image, _ in _images]
    truths = [boxes for _, boxes in _images]
    f1 = detection_scores(preds, truths)["f1"]
    mae = counting_scores(list(map(len, preds)), list(map(len, truths)))["mae"]
    return f1, mae, params


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data")
    ap.add_argument("--trials", type=int, default=500)
    ap.add_argument("--images", type=int, default=80)
    args = ap.parse_args()

    rng = random.Random(0)
    samples = load_split(args.data, "train")
    samples = rng.sample(samples, min(args.images, len(samples)))
    trials = [Params()] + [
        Params(**{k: rng.choice(v) for k, v in SPACE.items()}) for _ in range(args.trials - 1)
    ]
    with Pool(8, initializer=_load, initargs=(samples,)) as pool:
        results = pool.map(evaluate, trials, chunksize=4)

    # Shortlist by detection F1, then pick the best counter on validation, so the
    # count cannot be bought with false positives that cancel out missed apples.
    shortlist = sorted(results, key=lambda r: -r[0])[:20]
    _load_val = load_split(args.data, "val")
    _images.clear()
    _load(_load_val)
    final = [evaluate(params) for _, _, params in shortlist]
    best_f1 = max(f1 for f1, _, _ in final)
    f1, mae, best = min((r for r in final if r[0] >= 0.95 * best_f1), key=lambda r: r[1])
    print(f"validation: F1 {f1:.3f}, count MAE {mae:.2f}")
    print(best.to_dict())
    Path("configs/classical.json").write_text(json.dumps(best.to_dict(), indent=2) + "\n")


if __name__ == "__main__":
    main()
