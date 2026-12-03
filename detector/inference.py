"""Detector post-processing, single-image inference, and checkpoint I/O."""
from __future__ import annotations

import numpy as np
import torch

from detector.geometry import nms
from detector.model import FaceDetectorNet, IMG_SIZE, decode_raw, letterbox, to_tensor


@torch.no_grad()
def predict_batch(model, imgs, conf_thresh=0.5, iou_thresh=0.5, max_det=20, img_size=IMG_SIZE):
    return postprocess(model(imgs), conf_thresh, iou_thresh, max_det, img_size)


@torch.no_grad()
def postprocess(out, conf_thresh=0.5, iou_thresh=0.5, max_det=20, img_size=IMG_SIZE):
    out = out.float()
    obj_logit, boxes = decode_raw(out, img_size)
    scores = torch.sigmoid(obj_logit)
    results = []
    for batch_index in range(out.shape[0]):
        image_scores = scores[batch_index].flatten().cpu().numpy()
        image_boxes = boxes[batch_index].reshape(-1, 4).cpu().numpy()
        selected = image_scores >= conf_thresh
        image_scores, image_boxes = image_scores[selected], image_boxes[selected]
        if len(image_scores):
            x1 = np.clip(image_boxes[:, 0], 0, img_size)
            y1 = np.clip(image_boxes[:, 1], 0, img_size)
            x2 = np.clip(image_boxes[:, 0] + image_boxes[:, 2], 0, img_size)
            y2 = np.clip(image_boxes[:, 1] + image_boxes[:, 3], 0, img_size)
            image_boxes = np.stack([x1, y1, x2 - x1, y2 - y1], 1)
            valid = (image_boxes[:, 2] > 1) & (image_boxes[:, 3] > 1)
            image_boxes, image_scores = image_boxes[valid], image_scores[valid]
            keep = nms(image_boxes, image_scores, iou_thresh)[:max_det]
            image_boxes, image_scores = image_boxes[keep], image_scores[keep]
        results.append((image_boxes.reshape(-1, 4), image_scores.reshape(-1)))
    return results


def detect(model, img_rgb, conf_thresh=0.5, iou_thresh=0.5, device="cpu", img_size=IMG_SIZE):
    height, width = img_rgb.shape[:2]
    square, scale = letterbox(img_rgb, img_size)
    image_tensor = to_tensor(square).unsqueeze(0).to(device)
    boxes, scores = predict_batch(
        model, image_tensor, conf_thresh, iou_thresh, img_size=img_size
    )[0]
    faces = []
    for (x, y, box_width, box_height), score in zip(boxes, scores):
        x, y, box_width, box_height = x / scale, y / scale, box_width / scale, box_height / scale
        x2, y2 = min(x + box_width, width), min(y + box_height, height)
        x, y = max(x, 0.0), max(y, 0.0)
        if x2 - x < 2 or y2 - y < 2:
            continue
        faces.append(
            {
                "box": [
                    round(float(x), 1),
                    round(float(y), 1),
                    round(float(x2 - x), 1),
                    round(float(y2 - y), 1),
                ],
                "score": round(float(score), 4),
            }
        )
    return faces


def save_checkpoint(path, model, extra=None, config=None):
    checkpoint = {"model": model.state_dict(), "config": config or {}}
    if extra:
        checkpoint.update(extra)
    torch.save(checkpoint, path)


def load_detector(path, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    config = checkpoint.get("config", {})
    model = FaceDetectorNet(width=config.get("width", 32))
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    return model, config
