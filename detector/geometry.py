"""Bounding-box overlap, suppression, and target assignment operations."""
from __future__ import annotations

import numpy as np
import torch

from detector.model import IMG_SIZE


def _xyxy(boxes):
    return boxes[..., 0], boxes[..., 1], boxes[..., 0] + boxes[..., 2], boxes[..., 1] + boxes[..., 3]


def box_iou_xywh(a, b, eps=1e-7):
    ax1, ay1, ax2, ay2 = _xyxy(a)
    bx1, by1, bx2, by2 = _xyxy(b)
    inter_w = (torch.min(ax2, bx2) - torch.max(ax1, bx1)).clamp(min=0)
    inter_h = (torch.min(ay2, by2) - torch.max(ay1, by1)).clamp(min=0)
    inter = inter_w * inter_h
    union = (
        a[..., 2].clamp(min=0) * a[..., 3].clamp(min=0)
        + b[..., 2].clamp(min=0) * b[..., 3].clamp(min=0)
        - inter
    )
    return inter / (union + eps)


def box_giou_xywh(a, b, eps=1e-7):
    ax1, ay1, ax2, ay2 = _xyxy(a)
    bx1, by1, bx2, by2 = _xyxy(b)
    inter_w = (torch.min(ax2, bx2) - torch.max(ax1, bx1)).clamp(min=0)
    inter_h = (torch.min(ay2, by2) - torch.max(ay1, by1)).clamp(min=0)
    inter = inter_w * inter_h
    union = a[..., 2] * a[..., 3] + b[..., 2] * b[..., 3] - inter
    iou = inter / (union + eps)
    enclosing_w = torch.max(ax2, bx2) - torch.min(ax1, bx1)
    enclosing_h = torch.max(ay2, by2) - torch.min(ay1, by1)
    enclosing_area = enclosing_w * enclosing_h + eps
    return iou - (enclosing_area - union) / enclosing_area


def iou_one_to_many(box, boxes):
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[0] + box[2], boxes[:, 0] + boxes[:, 2])
    y2 = np.minimum(box[1] + box[3], boxes[:, 1] + boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    union = box[2] * box[3] + boxes[:, 2] * boxes[:, 3] - inter
    return inter / np.maximum(union, 1e-9)


def nms(boxes, scores, iou_thresh=0.5):
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    order = np.argsort(-scores, kind="stable")
    keep = []
    while order.size > 0:
        index = order[0]
        keep.append(int(index))
        if order.size == 1:
            break
        overlaps = iou_one_to_many(boxes[index], boxes[order[1:]])
        order = order[1:][overlaps <= iou_thresh]
    return keep


def build_targets(boxes_list, grid, img_size=IMG_SIZE, ignore_neighbors=False):
    batch_size = len(boxes_list)
    stride = img_size / grid
    obj_t = torch.zeros(batch_size, grid, grid)
    box_t = torch.zeros(batch_size, grid, grid, 4)
    weight = torch.ones(batch_size, grid, grid)
    for batch_index, boxes in enumerate(boxes_list):
        boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        if len(boxes) == 0:
            continue
        boxes = boxes[np.argsort(boxes[:, 2] * boxes[:, 3])]
        cells = []
        for x, y, width, height in boxes:
            grid_x = int(np.clip((x + width / 2) // stride, 0, grid - 1))
            grid_y = int(np.clip((y + height / 2) // stride, 0, grid - 1))
            cells.append((grid_y, grid_x))
            if ignore_neighbors:
                weight[
                    batch_index,
                    max(grid_y - 1, 0):grid_y + 2,
                    max(grid_x - 1, 0):grid_x + 2,
                ] = 0.0
        for (grid_y, grid_x), box in zip(cells, boxes):
            obj_t[batch_index, grid_y, grid_x] = 1.0
            box_t[batch_index, grid_y, grid_x] = torch.from_numpy(box)
            weight[batch_index, grid_y, grid_x] = 1.0
    return obj_t, box_t, weight
