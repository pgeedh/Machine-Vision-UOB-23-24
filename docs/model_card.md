---
license: cc-by-nc-sa-3.0
library_name: pytorch
pipeline_tag: object-detection
tags:
  - agriculture
  - apples
  - orchard
  - counting
  - centernet
datasets:
  - PruthviGeedh/minneapple-orchard-counting
---

# AppleNet: apple detection and counting in orchards

A CenterNet-style detector on a ResNet-34, fine-tuned on
[MinneApple](http://hdl.handle.net/11299/206575). Code, training and evaluation:
[github.com/pgeedh/Machine-Vision-UWE-UFMFRR-15-M-](https://github.com/pgeedh/Machine-Vision-UWE-UFMFRR-15-M-).

![Predictions](examples.jpg)

## Test results

Official MinneApple test set, 331 images, 12,285 apples.

| Count MAE | Count RMSE | R² | AP@0.5:0.95 | AP@0.5 | F1@0.5 |
|---:|---:|---:|---:|---:|---:|
| 7.0 | 9.5 | 0.74 | 0.404 | 0.780 | 0.74 |

The score threshold, 0.36, was chosen on validation.

## Use

```python
# pip install torch torchvision opencv-python-headless huggingface_hub
from huggingface_hub import hf_hub_download
import importlib.util

repo = "PruthviGeedh/applenet-orchard-counting"
spec = importlib.util.spec_from_file_location("detector", hf_hub_download(repo, "detector.py"))
detector = importlib.util.module_from_spec(spec)
spec.loader.exec_module(detector)

model = detector.load_model(hf_hub_download(repo, "applenet.pt"))
boxes, scores = detector.detect(model, "orchard.jpg")
print(int((scores >= 0.36).sum()), "apples")
```

The snippet runs `detector.py` from this repository, so read it first.

## Limits

- Trained and tested on one research orchard in Minnesota, filmed with a phone.
  Expect worse results elsewhere.
- Can count fallen apples visible under the canopy.
- Counts per image only. It does not track fruit across frames or see hidden fruit.

## License

Non-commercial, following the CC BY-NC-SA 3.0 US license of the training data by
Häni, Roy and Isler.
