"""Approach B: a CenterNet-style detector on an ImageNet-pretrained ResNet-34.

Each apple is predicted as a peak in a centre heatmap, with a width, height and
sub-pixel offset read from the same cell. All training tensors have fixed shapes,
which keeps it fast on Apple MPS as well as CUDA.
"""
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import ResNet34_Weights, resnet34

CROP = 384          # training crop in source pixels
SCALE = 1.5         # apples are tiny (median side about 22 px), so upscale
STRIDE = 4          # output stride of the prediction maps
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _conv(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))


def _head(channels, bias=0.0):
    last = nn.Conv2d(64, channels, 1)
    nn.init.constant_(last.bias, bias)
    return nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(True), last)


class AppleNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        net = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.stages = nn.ModuleList([net.layer1, net.layer2, net.layer3, net.layer4])
        self.lateral = nn.ModuleList([nn.Conv2d(c, 64, 1) for c in (64, 128, 256, 512)])
        self.smooth = nn.ModuleList([_conv(64, 64) for _ in range(3)])
        self.heat = _head(1, bias=-4.6)     # start near 1 % foreground
        self.size = _head(2, bias=2.0)
        self.offset = _head(2)

    def forward(self, x):
        features = []
        x = self.stem(x)
        for stage in self.stages:
            x = stage(x)
            features.append(x)
        x = self.lateral[3](features[3])
        for i in (2, 1, 0):
            x = self.smooth[i](self.lateral[i](features[i]) + F.interpolate(x, scale_factor=2))
        return self.heat(x), self.size(x), self.offset(x)


def normalise(batch):
    """uint8 (N, H, W, 3) BGR tensor to a normalised RGB float tensor."""
    x = batch.flip(-1).permute(0, 3, 1, 2).contiguous().float() / 255
    mean = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def decode(heat, size, offset, top_k=500, min_score=0.05):
    """Boxes and scores (input pixels) from the maps of a single image."""
    heat = heat.sigmoid()
    heat = heat * (heat == F.max_pool2d(heat, 3, 1, 1))
    height, width = heat.shape[-2:]
    scores, index = heat.flatten().topk(min(top_k, height * width))
    keep = scores >= min_score
    scores, index = scores[keep].cpu(), index[keep].cpu()
    centre = torch.stack([index % width, index // width], 1).float()
    centre = centre + offset[0].flatten(1).cpu()[:, index].T
    wh = size[0].flatten(1).cpu()[:, index].T.clamp(min=0)
    boxes = torch.cat([centre - wh / 2, centre + wh / 2], 1) * STRIDE
    return boxes.numpy(), scores.numpy()


def load_model(weights, device=None):
    device = device or pick_device()
    model = AppleNet(pretrained=False)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return model.to(device).eval()


@torch.no_grad()
def detect(model, image):
    """Return (boxes, scores) for a BGR image or an image path."""
    if not isinstance(image, np.ndarray):
        image = cv2.imread(str(image))
    height, width = image.shape[:2]
    resized = cv2.resize(image, (round(width * SCALE), round(height * SCALE)))
    pad_h, pad_w = -resized.shape[0] % 32, -resized.shape[1] % 32
    padded = cv2.copyMakeBorder(resized, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT)
    device = next(model.parameters()).device
    batch = normalise(torch.from_numpy(padded)[None].to(device))
    boxes, scores = decode(*model(batch))
    boxes = boxes / SCALE
    boxes[:, 0::2] = boxes[:, 0::2].clip(0, width)
    boxes[:, 1::2] = boxes[:, 1::2].clip(0, height)
    return boxes, scores
