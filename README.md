# Apple counting in orchards

Counting apples in photographs of orchard trees, two ways: a hand-built colour and
watershed pipeline, and a small neural detector. Both are scored on the official
[MinneApple](http://hdl.handle.net/11299/206575) test set.

![Ground truth, classical and AppleNet predictions on three test images](results/examples.jpg)

[Model](https://huggingface.co/PruthviGeedh/applenet-orchard-counting) ·
[Dataset](https://huggingface.co/datasets/PruthviGeedh/minneapple-orchard-counting) ·
[Assignment brief](docs/assignment-brief.pdf)

## Results

331 test images with 12,285 labelled apples. All settings were chosen on a separate
validation split.

| Method | Count MAE | Count RMSE | R² | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Always guess the training average | 16.4 | 19.6 | -0.10 | | | |
| Classical: colour + watershed | 22.0 | 27.4 | -1.16 | 0.28 | 0.44 | 0.34 |
| **AppleNet** | **7.0** | **9.5** | **0.74** | **0.72** | **0.77** | **0.74** |

MAE is the average number of apples by which a per-image count is wrong. Precision,
recall and F1 use an IoU threshold of 0.5.

![Predicted against labelled counts](results/counts.png)

### Against the published baselines

Detection AP with the COCO protocol. The baseline rows are from Table II of the
[MinneApple paper](https://arxiv.org/abs/1909.06441) and were not rerun here.

| Detector | AP@0.5:0.95 | AP@0.5 | AP@0.75 |
|---|---:|---:|---:|
| Tiled Faster R-CNN | 0.341 | 0.639 | 0.339 |
| Faster R-CNN | 0.438 | 0.775 | 0.455 |
| Mask R-CNN | 0.433 | 0.763 | 0.449 |
| AppleNet (ResNet-34) | 0.404 | 0.780 | 0.383 |

AppleNet finds apples about as well as these at IoU 0.5, and draws looser boxes:
it is behind at the stricter thresholds.

## What the numbers say

**The classical method is worse than guessing.** It responds to anything red and
apple-sized, including the fruit lying on the ground, which the labels leave out on
purpose. In the first example above it reports 72 apples where 22 are on the tree.
It looked far better on validation (MAE 7.6) than on test (22.0): thresholds tuned
on a few orchard rows did not carry over to new ones. It also misses green and
yellow fruit by design.

**AppleNet holds up, with limits.** Count MAE ranges from 4.5 to 9.8 across the four
test groups:

| Test group | Images | Labelled | Predicted by AppleNet | MAE |
|---|---:|---:|---:|---:|
| dataset1 | 94 | 2,692 | 3,573 | 9.8 |
| dataset2 | 102 | 2,319 | 2,637 | 4.6 |
| dataset3 | 93 | 5,014 | 4,565 | 7.8 |
| dataset4 | 42 | 2,260 | 2,209 | 4.5 |

It over-counts `dataset1` by a third. In the examples from that group, some of the
extra detections are fallen apples visible under the canopy.

**This is not a yield estimate.** Counts are per image. Consecutive video frames see
the same apples, and hidden fruit is not counted at all. Estimating a row's yield
would need tracking or 3D reconstruction.

## How it works

```mermaid
flowchart LR
    I[Orchard image] --> C1[Lab and HSV<br>red threshold] --> C2[Morphology and<br>hole filling] --> C3[Watershed on<br>distance transform] --> N1[Count]
    I --> D1[ResNet-34 with<br>feature pyramid] --> D2[Centre heatmap,<br>size, offset] --> D3[Peaks above<br>threshold] --> N2[Count]
```

**Classical** ([classical.py](applecount/classical.py)). Pixels are kept if they are
red in both HSV and Lab space. Touching apples are split by a watershed seeded at
distance-transform peaks. Its eight parameters come from a 500-trial random search
([tune_classical.py](scripts/tune_classical.py)).

**AppleNet** ([detector.py](applecount/detector.py)). A CenterNet-style detector
([Zhou et al., 2019](https://arxiv.org/abs/1904.07850)) on an ImageNet-pretrained
ResNet-34, 21.6 million parameters. Each apple is a peak in a heatmap at a quarter
of the input resolution. Images are upscaled 1.5 times first, because the median
apple is only about 22 pixels across. It was trained for 40 epochs on random 384 px
crops with flips, rescaling and colour jitter.

Inference on an Apple M6 takes about 0.10 s per 720×1280 image for AppleNet and
0.05 s for the classical pipeline.

## Data split

| Split | Images | Apples | Source |
|---|---:|---:|---|
| Train | 566 | 24,196 | official training set, minus two sequences |
| Validation | 104 | 3,986 | two whole capture sequences |
| Test | 331 | 12,285 | official test set |

The images are video frames, so a random split would put near-duplicates on both
sides. Validation therefore holds out whole sequences.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Count apples in your own photo with the trained model:

```bash
curl -L --create-dirs -o weights/applenet.pt \
  https://huggingface.co/PruthviGeedh/applenet-orchard-counting/resolve/main/applenet.pt
python scripts/predict.py orchard.jpg --out counted.jpg
```

Reproduce the results (about 3 GB of downloads; training took under an hour on an
Apple M6 with 16 GB, and also runs on CUDA):

```bash
python scripts/download_data.py
python scripts/tune_classical.py     # writes configs/classical.json
python scripts/train.py              # writes weights/applenet.pt
python scripts/evaluate.py           # writes results/
pytest
```

## Layout

```
applecount/   data loading, both methods, metrics
scripts/      download, tune, train, evaluate, predict, publish
configs/      tuned classical parameters
results/      metrics, figures, training history
docs/         assignment brief, model and dataset cards
tests/        unit tests
```

## Background

This started as the apple counting assignment for UFMFRR-15-M Machine Vision at UWE
Bristol (2023–24). The code, experiments and results here were built in December
2026 to answer that brief. They are not the original coursework submission.

## License and credit

Code is [MIT](LICENSE). MinneApple images, and the figures made from them, are
[CC BY-NC-SA 3.0 US](https://creativecommons.org/licenses/by-nc-sa/3.0/us/) by
Häni, Roy and Isler, so treat the trained weights as non-commercial too. The
assignment brief belongs to UWE Bristol.

> Häni, N., Roy, P. and Isler, V. (2020). MinneApple: A Benchmark Dataset for Apple
> Detection and Segmentation. *IEEE Robotics and Automation Letters*, 5(2), 852-858.
