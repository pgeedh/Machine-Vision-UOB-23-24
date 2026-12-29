"""Fine-tune the detector. The checkpoint with the best validation AP50 is kept."""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from applecount.data import load_split                    # noqa: E402
from applecount.detector import (CROP, SCALE, STRIDE, AppleNet, detect,  # noqa: E402
                                 normalise, pick_device)
from applecount.metrics import average_precision          # noqa: E402


INPUT = int(CROP * SCALE)
MAP = INPUT // STRIDE


def encode(boxes):
    """Heatmap, size, offset and centre mask for boxes in input pixels."""
    heat = np.zeros((1, MAP, MAP), np.float32)
    size = np.zeros((2, MAP, MAP), np.float32)
    offset = np.zeros((2, MAP, MAP), np.float32)
    mask = np.zeros((1, MAP, MAP), np.float32)
    ys, xs = np.mgrid[0:MAP, 0:MAP]
    for x1, y1, x2, y2 in boxes / STRIDE:
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        ix, iy = min(int(cx), MAP - 1), min(int(cy), MAP - 1)
        sigma = max(min(x2 - x1, y2 - y1) / 6, 0.7)
        gaussian = np.exp(-((xs - ix) ** 2 + (ys - iy) ** 2) / (2 * sigma ** 2))
        heat[0] = np.maximum(heat[0], gaussian)
        size[:, iy, ix] = x2 - x1, y2 - y1
        offset[:, iy, ix] = cx - ix, cy - iy
        mask[0, iy, ix] = 1
    return heat, size, offset, mask


def loss_fn(outputs, heat, size, offset, mask):
    """Penalty-reduced focal loss on centres, L1 on size and offset."""
    logits, pred_size, pred_offset = outputs
    p = logits.sigmoid()
    positive = heat.eq(1).float()
    focal = -(F.logsigmoid(logits) * (1 - p) ** 2 * positive
              + F.logsigmoid(-logits) * p ** 2 * (1 - heat) ** 4 * (1 - positive))
    n = mask.sum().clamp(min=1)
    l_size = ((pred_size - size).abs() * mask).sum() / n
    l_offset = ((pred_offset - offset).abs() * mask).sum() / n
    return focal.sum() / n + 0.1 * l_size + l_offset


class Crops(torch.utils.data.Dataset):
    """Random scaled crops with flip and colour jitter."""

    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, boxes = self.samples[i]
        image = cv2.imread(str(path))
        h, w = image.shape[:2]
        side = min(int(CROP * random.uniform(0.75, 1.35)), h, w)

        # Centre most crops on an apple so that few are pure background.
        if len(boxes) and random.random() < 0.9:
            box = boxes[random.randrange(len(boxes))]
            cx, cy = (box[:2] + box[2:]) / 2
            x0 = int(np.clip(cx - random.uniform(0, side), 0, w - side))
            y0 = int(np.clip(cy - random.uniform(0, side), 0, h - side))
        else:
            x0, y0 = random.randint(0, w - side), random.randint(0, h - side)

        crop = cv2.resize(image[y0:y0 + side, x0:x0 + side], (INPUT, INPUT))
        clipped = np.clip(boxes - [x0, y0, x0, y0], 0, side)
        area = np.prod(clipped[:, 2:] - clipped[:, :2], axis=1)
        full = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
        clipped = clipped[area > 0.3 * full] * (INPUT / side)

        if random.random() < 0.5:
            crop = crop[:, ::-1]
            clipped = clipped[:, [2, 1, 0, 3]] * [-1, 1, -1, 1] + [INPUT, 0, INPUT, 0]

        hsv = cv2.cvtColor(np.ascontiguousarray(crop), cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 0] = (hsv[..., 0] + random.uniform(-4, 4)) % 180
        hsv[..., 1:] = np.clip(hsv[..., 1:] * [random.uniform(0.7, 1.3), random.uniform(0.6, 1.4)], 0, 255)
        crop = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        return (crop, *encode(clipped))


def validate(model, samples):
    model.eval()
    out = [detect(model, path) for path, _ in samples]
    return average_precision([o[0] for o in out], [o[1] for o in out], [b for _, b in samples])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--out", default="weights/applenet.pt")
    args = ap.parse_args()

    random.seed(0)
    torch.manual_seed(0)
    device = pick_device()
    train, val = load_split(args.data, "train"), load_split(args.data, "val")
    loader = torch.utils.data.DataLoader(
        Crops(train), batch_size=args.batch, shuffle=True, num_workers=2,
        persistent_workers=True, drop_last=True,
    )
    model = AppleNet().to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimiser, args.lr, total_steps=args.epochs * len(loader), pct_start=0.1)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    history, best = [], 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        start, total = time.time(), 0.0
        for batch in loader:
            images, *targets = [t.to(device) for t in batch]
            loss = loss_fn(model(normalise(images)), *targets)
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10)
            optimiser.step()
            schedule.step()
            total += loss.item()

        record = {"epoch": epoch, "loss": round(total / len(loader), 4)}
        if epoch % 5 == 0 or epoch == args.epochs:
            record["val_ap50"] = round(validate(model, val), 4)
            if record["val_ap50"] > best:
                best = record["val_ap50"]
                torch.save(model.state_dict(), args.out)
        history.append(record)
        Path("results").mkdir(exist_ok=True)
        Path("results/training_history.json").write_text(json.dumps(history, indent=2) + "\n")
        print(record, f"{time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
