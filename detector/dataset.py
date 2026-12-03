"""Face detector dataset, augmentation, and visualization helpers."""
from __future__ import annotations

import os

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

import crops
from detector import detector_lib as D


def _clip_boxes(boxes, width, height):
    x1 = np.clip(boxes[:, 0], 0, width)
    y1 = np.clip(boxes[:, 1], 0, height)
    x2 = np.clip(boxes[:, 0] + boxes[:, 2], 0, width)
    y2 = np.clip(boxes[:, 1] + boxes[:, 3], 0, height)
    return np.stack([x1, y1, x2 - x1, y2 - y1], 1)


def augment(img, boxes, rng):
    boxes = np.asarray(boxes, np.float32).reshape(-1, 4).copy()
    height, width = img.shape[:2]

    if len(boxes) and rng.random() < 0.6:
        areas = boxes[:, 2] * boxes[:, 3]
        center_x = boxes[:, 0] + boxes[:, 2] / 2
        center_y = boxes[:, 1] + boxes[:, 3] / 2
        for _ in range(10):
            crop_width = max(int(width * rng.uniform(0.55, 1.0)), 16)
            crop_height = max(int(height * rng.uniform(0.55, 1.0)), 16)
            x0 = int(rng.integers(0, width - crop_width + 1))
            y0 = int(rng.integers(0, height - crop_height + 1))
            inside = (
                (center_x > x0)
                & (center_x < x0 + crop_width)
                & (center_y > y0)
                & (center_y < y0 + crop_height)
            )
            if not inside.any():
                continue
            shifted = boxes - np.array([x0, y0, 0, 0], np.float32)
            clipped = _clip_boxes(shifted, crop_width, crop_height)
            visible = clipped[:, 2] * clipped[:, 3] / np.maximum(areas, 1e-6)
            if (visible[inside] < 0.7).any() or (visible[~inside] > 0.25).any():
                continue
            img = img[y0:y0 + crop_height, x0:x0 + crop_width]
            boxes = clipped[inside]
            break

    if rng.random() < 0.25:
        height, width = img.shape[:2]
        factor = rng.uniform(1.0, 1.6)
        canvas_height, canvas_width = int(height * factor), int(width * factor)
        canvas = np.empty((canvas_height, canvas_width, 3), np.uint8)
        canvas[:] = img.reshape(-1, 3).mean(0).astype(np.uint8)
        offset_x = int(rng.integers(0, canvas_width - width + 1))
        offset_y = int(rng.integers(0, canvas_height - height + 1))
        canvas[offset_y:offset_y + height, offset_x:offset_x + width] = img
        img = canvas
        boxes[:, 0] += offset_x
        boxes[:, 1] += offset_y

    if rng.random() < 0.5:
        width = img.shape[1]
        img = img[:, ::-1]
        boxes[:, 0] = width - boxes[:, 0] - boxes[:, 2]

    if rng.random() < 0.8:
        adjusted = img.astype(np.float32)
        adjusted = adjusted * rng.uniform(0.65, 1.35) + rng.uniform(-35, 35)
        adjusted = adjusted * rng.uniform(0.9, 1.1, size=3)
        img = np.clip(adjusted, 0, 255).astype(np.uint8)
    if rng.random() < 0.08:
        gray = cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2GRAY)
        img = np.stack([gray] * 3, -1)
    if rng.random() < 0.2:
        kernel_size = int(rng.choice([3, 5]))
        img = cv2.GaussianBlur(np.ascontiguousarray(img), (kernel_size, kernel_size), 0)
    return np.ascontiguousarray(img), boxes


class FaceDataset(Dataset):
    def __init__(self, records, data_dir, img_size=224, train=False):
        self.records, self.data_dir, self.img_size, self.train = records, data_dir, img_size, train

    def __len__(self):
        return len(self.records)

    def load(self, index):
        record = self.records[index]
        img = crops.load_rgb(os.path.join(self.data_dir, record["file"]))
        boxes = np.array([face["box"] for face in record["faces"]], np.float32).reshape(-1, 4)
        return img, boxes

    def __getitem__(self, index):
        img, boxes = self.load(index)
        if self.train:
            img, boxes = augment(img, boxes, np.random.default_rng())
        square, scale = D.letterbox(img, self.img_size)
        return D.to_tensor(square), (boxes * scale).astype(np.float32)


def collate(batch):
    return torch.stack([item[0] for item in batch]), [item[1] for item in batch]


def make_loader(records, cfg, train, batch=None):
    dataset = FaceDataset(records, cfg["data_dir"], cfg["img_size"], train)
    workers = int(cfg.get("num_workers", 2))
    return DataLoader(
        dataset,
        batch_size=batch or cfg["batch"],
        shuffle=train,
        drop_last=train and len(dataset) > cfg["batch"],
        num_workers=workers,
        collate_fn=collate,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
    )


def tensor_to_img(tensor):
    return (tensor.permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)


def draw(img, boxes=(), color=(0, 255, 0), scores=None, thick=2):
    img = np.ascontiguousarray(img.copy())
    for index, box in enumerate(np.asarray(boxes).reshape(-1, 4)):
        x, y, width, height = [int(round(value)) for value in box]
        cv2.rectangle(img, (x, y), (x + width, y + height), color, thick)
        if scores is not None:
            cv2.putText(
                img,
                f"{scores[index]:.2f}",
                (x, max(y - 3, 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                color,
                1,
            )
    return img
