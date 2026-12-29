---
license: cc-by-nc-sa-3.0
task_categories:
  - object-detection
tags:
  - agriculture
  - apples
  - orchard
  - counting
pretty_name: MinneApple boxes with a sequence-level validation split
size_categories:
  - 1K<n<10K
---

# MinneApple: boxes with a sequence-level validation split

A repackaging of the detection part of [MinneApple](http://hdl.handle.net/11299/206575)
so it loads directly with `datasets`, used by
[this apple counting project](https://github.com/pgeedh/Machine-Vision-UWE-UFMFRR-15-M-).

| split | images | apples | source |
|---|---:|---:|---|
| train | 566 | 24,196 | official training set, minus two sequences |
| validation | 104 | 3,986 | sequences `20150921_131453` and `20150921_132245` |
| test | 331 | 12,285 | official test set and labels (released 2022) |

```python
from datasets import load_dataset

ds = load_dataset("PruthviGeedh/minneapple-orchard-counting")
ds["train"][0]["objects"]["bbox"]   # [x, y, width, height] per apple
```

Changes from the original: instance masks in the training set were converted to
boxes, and two whole capture sequences were set aside for validation. Images are
unmodified. Instance masks are not included here.

## License and credit

All images and annotations are by Nicolai Häni, Pravakar Roy and Volkan Isler,
University of Minnesota, released under
[CC BY-NC-SA 3.0 US](https://creativecommons.org/licenses/by-nc-sa/3.0/us/).
This repackaging is shared under the same license: non-commercial use only.

> Häni, N., Roy, P. and Isler, V. (2020). MinneApple: A Benchmark Dataset for Apple
> Detection and Segmentation. *IEEE Robotics and Automation Letters*, 5(2), 852-858.
> [arXiv:1909.06441](https://arxiv.org/abs/1909.06441)
