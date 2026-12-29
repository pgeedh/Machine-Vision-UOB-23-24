"""Count apples in one image."""
import argparse
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from applecount import classical  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("image")
    ap.add_argument("--method", choices=["applenet", "classical"], default="applenet")
    ap.add_argument("--weights", default=ROOT / "weights/applenet.pt")
    ap.add_argument("--threshold", type=float, help="defaults to the value chosen on validation")
    ap.add_argument("--out", help="save the image with boxes drawn")
    args = ap.parse_args()

    image = cv2.imread(args.image)
    if image is None:
        sys.exit(f"cannot read {args.image}")
    if args.method == "classical":
        config = json.loads((ROOT / "configs/classical.json").read_text())
        boxes = classical.detect(image, classical.Params(**config))
    else:
        from applecount.detector import detect, load_model

        threshold = args.threshold
        if threshold is None:
            threshold = json.loads((ROOT / "results/metrics.json").read_text())["score_threshold"]
        boxes, scores = detect(load_model(args.weights), image)
        boxes = boxes[scores >= threshold]

    print(f"{len(boxes)} apples")
    if args.out:
        for x1, y1, x2, y2 in boxes.round().astype(int):
            cv2.rectangle(image, (x1, y1), (x2, y2), (255, 80, 255), 2)
        cv2.imwrite(args.out, image)


if __name__ == "__main__":
    main()
