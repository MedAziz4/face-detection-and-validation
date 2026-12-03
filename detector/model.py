"""Face detector architecture and image tensor preparation."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

IMG_SIZE = 224
STRIDE = 16
PAD_VALUE = 114
FOCAL_ALPHA = 0.25
FOCAL_GAMMA = 2.0


def letterbox(img, size=IMG_SIZE):
    """Resize an RGB image into a top-left-aligned square and return its scale."""
    h, w = img.shape[:2]
    scale = size / float(max(h, w))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    try:
        import cv2

        interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        resized = cv2.resize(img, (nw, nh), interpolation=interp)
    except ImportError:
        from PIL import Image

        resample = Image.Resampling.BOX if scale < 1 else Image.Resampling.BILINEAR
        resized = np.asarray(Image.fromarray(img).resize((nw, nh), resample=resample))
    canvas = np.full((size, size, 3), PAD_VALUE, dtype=np.uint8)
    canvas[:nh, :nw] = resized
    return canvas, scale


def to_tensor(img_sq):
    """Convert RGB uint8 HWC image to a float CHW tensor in [0, 1]."""
    return torch.from_numpy(np.ascontiguousarray(img_sq)).permute(2, 0, 1).float().div_(255.0)


def conv_bn_relu(cin, cout, stride=1, dilation=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride=stride, padding=dilation, dilation=dilation, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class FaceDetectorNet(nn.Module):
    """Small single-stage CNN that predicts one face box per grid cell."""

    def __init__(self, width=32):
        super().__init__()
        c0, c1, c2, c3 = width, width * 2, width * 4, width * 8
        self.block1 = nn.Sequential(conv_bn_relu(3, c0, 2), conv_bn_relu(c0, c0))
        self.block2 = nn.Sequential(conv_bn_relu(c0, c1, 2), conv_bn_relu(c1, c1))
        self.block3 = nn.Sequential(conv_bn_relu(c1, c2, 2), conv_bn_relu(c2, c2))
        self.block4 = nn.Sequential(conv_bn_relu(c2, c3, 2), conv_bn_relu(c3, c3))
        self.block5 = nn.Sequential(
            conv_bn_relu(c3, c3, dilation=2),
            conv_bn_relu(c3, c3, dilation=4),
        )
        self.head = nn.Conv2d(c3, 5, kernel_size=1)
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)
        with torch.no_grad():
            self.head.bias[0] = -math.log((1 - 0.01) / 0.01)
            self.head.bias[3] = math.log(0.25 / 0.75)
            self.head.bias[4] = math.log(0.25 / 0.75)

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        return self.head(x)


def count_params(model):
    return sum(parameter.numel() for parameter in model.parameters())


def decode_raw(out, img_size=IMG_SIZE):
    """Decode grid predictions into objectness logits and xywh pixel boxes."""
    _, _, grid_h, grid_w = out.shape
    stride = img_size / grid_h
    gy, gx = torch.meshgrid(
        torch.arange(grid_h, device=out.device),
        torch.arange(grid_w, device=out.device),
        indexing="ij",
    )
    obj_logit = out[:, 0]
    cx = (gx + torch.sigmoid(out[:, 1])) * stride
    cy = (gy + torch.sigmoid(out[:, 2])) * stride
    width = torch.sigmoid(out[:, 3]) * img_size
    height = torch.sigmoid(out[:, 4]) * img_size
    boxes = torch.stack([cx - width / 2, cy - height / 2, width, height], dim=-1)
    return obj_logit, boxes
