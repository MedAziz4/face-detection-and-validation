"""Load training configuration and launch the detector training workflow."""
from __future__ import annotations

import json
import os
import sys

import cv2

from detector.dataset import FaceDataset, augment, collate, draw, make_loader, tensor_to_img
from detector.evaluation import evaluate, large_frontal_masks, plot_history
from detector.trainer import train

cv2.setNumThreads(0)

DEFAULT_CFG = dict(
    data_dir="data/detector",
    ckpt_dir="artifacts/detector/checkpoints",
    out_dir="reports/detector",
    img_size=224,
    width=32,
    batch=32,
    epochs=60,
    lr=2e-3,
    wd=5e-4,
    lambda_box=2.0,
    obj_loss="focal",
    ckpt_every=5,
    num_workers=2,
    large_face_px=40,
    seed=0,
    resume=True,
    amp=True,
)


def load_cfg(path=None):
    cfg = dict(DEFAULT_CFG)
    if path is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "train_config.json")
    if path and os.path.exists(path):
        with open(path) as stream:
            cfg.update(json.load(stream))
    return cfg


if __name__ == "__main__":
    train(load_cfg(sys.argv[1] if len(sys.argv) > 1 else None))
