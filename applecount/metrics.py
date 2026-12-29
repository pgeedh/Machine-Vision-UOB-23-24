"""Counting and detection metrics."""
import numpy as np


def iou_matrix(a, b):
    """Pairwise IoU of two (N, 4) / (M, 4) box arrays."""
    top_left = np.maximum(a[:, None, :2], b[None, :, :2])
    bottom_right = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(bottom_right - top_left, 0, None), axis=2)
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def match(pred, truth, threshold=0.5):
    """Greedy one-to-one matching. `pred` must be sorted by descending score.

    Returns a boolean array marking which predictions are true positives.
    """
    hit = np.zeros(len(pred), dtype=bool)
    if len(pred) == 0 or len(truth) == 0:
        return hit
    ious = iou_matrix(pred, truth)
    for i in range(len(pred)):
        j = ious[i].argmax()
        if ious[i, j] >= threshold:
            hit[i] = True
            ious[:, j] = -1
    return hit


def detection_scores(preds, truths, threshold=0.5):
    """Precision, recall and F1 pooled over all images."""
    tp = sum(match(p, t, threshold).sum() for p, t in zip(preds, truths))
    n_pred, n_true = sum(map(len, preds)), sum(map(len, truths))
    precision = tp / max(n_pred, 1)
    recall = tp / max(n_true, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    return {"precision": float(precision), "recall": float(recall), "f1": float(f1)}


def average_precision(preds, scores, truths, threshold=0.5):
    """All-point interpolated AP at one IoU threshold."""
    hits, conf = [], []
    for p, s, t in zip(preds, scores, truths):
        order = np.argsort(-s, kind="stable")
        hits.append(match(p[order], t, threshold))
        conf.append(s[order])
    hits, conf = np.concatenate(hits), np.concatenate(conf)
    hits = hits[np.argsort(-conf, kind="stable")]
    tp = np.cumsum(hits)
    recall = tp / max(sum(map(len, truths)), 1)
    precision = tp / np.arange(1, len(hits) + 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.sum(np.diff(recall, prepend=0) * precision))


def counting_scores(predicted, actual):
    """Per-image counting errors."""
    predicted, actual = np.asarray(predicted, float), np.asarray(actual, float)
    error = predicted - actual
    spread = np.sum((actual - actual.mean()) ** 2)
    return {
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt((error ** 2).mean())),
        "bias": float(error.mean()),
        "r2": float(1 - np.sum(error ** 2) / spread) if spread else float("nan"),
        "total_predicted": int(predicted.sum()),
        "total_actual": int(actual.sum()),
    }
