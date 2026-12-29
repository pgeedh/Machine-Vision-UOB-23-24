"""Score both approaches on the official test set and draw the result figures.

Every setting, including the detector's score threshold, is chosen on the
validation split. The test set is only read to report numbers.
"""
import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402
from pycocotools.coco import COCO  # noqa: E402
from pycocotools.cocoeval import COCOeval  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from applecount import classical  # noqa: E402
from applecount.data import load_split  # noqa: E402
from applecount.detector import detect, load_model  # noqa: E402
from applecount.metrics import counting_scores, detection_scores  # noqa: E402

BLUE, ORANGE = "#2a78d6", "#eb6834"


def run_detector(model, samples):
    return [detect(model, path) for path, _ in samples]


def pick_threshold(outputs, truths):
    """Score threshold with the lowest validation counting error."""
    actual = list(map(len, truths))
    grid = np.round(np.arange(0.10, 0.71, 0.01), 2)
    errors = [counting_scores([(s >= t).sum() for _, s in outputs], actual)["mae"] for t in grid]
    return float(grid[int(np.argmin(errors))])


def summarise(preds, truths):
    scores = counting_scores(list(map(len, preds)), list(map(len, truths)))
    scores.update(detection_scores(preds, truths))
    return scores


def coco_scores(truths, raw):
    """AP with the official COCO protocol (101 recall points, 100 detections per image)."""
    truth = COCO()
    truth.dataset = {
        "images": [{"id": i} for i in range(len(truths))],
        "categories": [{"id": 1}],
        "annotations": [],
    }
    detections = []
    for i, (boxes, (found, scores)) in enumerate(zip(truths, raw)):
        for x1, y1, x2, y2 in boxes.tolist():
            truth.dataset["annotations"].append({
                "id": len(truth.dataset["annotations"]) + 1, "image_id": i, "category_id": 1,
                "bbox": [x1, y1, x2 - x1, y2 - y1], "area": (x2 - x1) * (y2 - y1), "iscrowd": 0})
        for (x1, y1, x2, y2), score in zip(found.tolist(), scores.tolist()):
            detections.append({"image_id": i, "category_id": 1, "score": score,
                               "bbox": [x1, y1, x2 - x1, y2 - y1]})
    with contextlib.redirect_stdout(io.StringIO()):
        truth.createIndex()
        run = COCOeval(truth, truth.loadRes(detections), "bbox")
        run.evaluate()
        run.accumulate()
        run.summarize()
    return {"ap": float(run.stats[0]), "ap50": float(run.stats[1]), "ap75": float(run.stats[2])}


def draw(image, boxes, colour, label):
    canvas = image.copy()
    for x1, y1, x2, y2 in boxes.round().astype(int):
        cv2.rectangle(canvas, (x1, y1), (x2, y2), colour, 2)
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 70), (20, 20, 20), -1)
    cv2.putText(canvas, f"{label}: {len(boxes)}", (18, 49), cv2.FONT_HERSHEY_SIMPLEX,
                1.3, (255, 255, 255), 2, cv2.LINE_AA)
    return canvas


def figure_examples(samples, preds_a, preds_b, out):
    """Three test images spread across sparse, typical and dense scenes."""
    order = np.argsort([len(boxes) for _, boxes in samples])
    rows = []
    for i in order[[int(len(order) * q) for q in (0.2, 0.55, 0.9)]]:
        image = cv2.imread(str(samples[i][0]))
        panels = [
            draw(image, samples[i][1], (0, 215, 255), "Ground truth"),
            draw(image, preds_a[i], (255, 160, 0), "Classical"),
            draw(image, preds_b[i], (255, 80, 255), "AppleNet"),
        ]
        gap = np.full((image.shape[0], 12, 3), 255, np.uint8)
        rows.append(np.hstack([panels[0], gap, panels[1], gap, panels[2]]))
    gap = np.full((12, rows[0].shape[1], 3), 255, np.uint8)
    sheet = np.vstack([rows[0], gap, rows[1], gap, rows[2]])
    sheet = cv2.resize(sheet, None, fx=0.45, fy=0.45, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])


def figure_counts(actual, methods, out):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.4), sharex=True, sharey=True)
    limit = max(max(actual), *(max(p) for _, p, _, _ in methods)) * 1.05
    for ax, (name, predicted, colour, scores) in zip(axes, methods):
        ax.plot([0, limit], [0, limit], color="#999999", lw=1, ls="--")
        ax.scatter(actual, predicted, s=14, color=colour, alpha=0.65, lw=0)
        ax.set_title(f"{name}\nMAE {scores['mae']:.1f}   R² {scores['r2']:.2f}", fontsize=11)
        ax.set_xlabel("Labelled apples per image")
        ax.set(xlim=(0, limit), ylim=(0, limit), aspect="equal")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Predicted apples per image")
    fig.tight_layout()
    fig.savefig(out, dpi=170)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data")
    ap.add_argument("--weights", default="weights/applenet.pt")
    args = ap.parse_args()
    out = Path("results")
    out.mkdir(exist_ok=True)

    model = load_model(args.weights)
    params = classical.Params(**json.loads(Path("configs/classical.json").read_text()))
    val, test = load_split(args.data, "val"), load_split(args.data, "test")
    threshold = pick_threshold(run_detector(model, val), [b for _, b in val])

    truths = [boxes for _, boxes in test]
    actual = list(map(len, truths))
    raw = run_detector(model, test)
    preds_b = [boxes[scores >= threshold] for boxes, scores in raw]
    preds_a = [classical.detect(cv2.imread(str(path)), params) for path, _ in test]

    train_mean = round(float(np.mean([len(b) for _, b in load_split(args.data, "train")])))
    results = {
        "test_images": len(test),
        "test_apples": sum(actual),
        "score_threshold": threshold,
        "baseline_train_mean": counting_scores([train_mean] * len(test), actual),
        "classical": summarise(preds_a, truths),
        "applenet": summarise(preds_b, truths),
    }
    results["applenet"]["coco"] = coco_scores(truths, raw)

    by_row = {}
    for name in sorted({path.name.split("_")[0] for path, _ in test}):
        keep = [i for i, (path, _) in enumerate(test) if path.name.startswith(name + "_")]
        by_row[name] = {"images": len(keep)}
        for key, preds in (("classical", preds_a), ("applenet", preds_b)):
            by_row[name][key] = summarise([preds[i] for i in keep], [truths[i] for i in keep])
    results["by_test_set"] = by_row

    (out / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    figure_examples(test, preds_a, preds_b, out / "examples.jpg")
    figure_counts(actual, [
        ("Classical", list(map(len, preds_a)), BLUE, results["classical"]),
        ("AppleNet", list(map(len, preds_b)), ORANGE, results["applenet"]),
    ], out / "counts.png")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
