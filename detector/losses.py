"""Objectness and bounding-box loss functions."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from detector.geometry import box_giou_xywh, box_iou_xywh
from detector.model import FOCAL_ALPHA, FOCAL_GAMMA, decode_raw


def focal_loss(logits, targets, weight, alpha=FOCAL_ALPHA, gamma=FOCAL_GAMMA):
    probabilities = torch.sigmoid(logits)
    cross_entropy = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_t = probabilities * targets + (1 - probabilities) * (1 - targets)
    alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
    return (alpha_t * (1 - p_t) ** gamma * cross_entropy * weight).sum()


def sampled_bce(logits, targets, weight, neg_ratio=3):
    positive = (targets > 0.5) & (weight > 0)
    negative = (targets < 0.5) & (weight > 0)
    positive_count = int(positive.sum().item())
    negative_count = min(int(negative.sum().item()), max(neg_ratio * max(positive_count, 1), 16))
    negative_indices = torch.nonzero(negative.flatten()).squeeze(1)
    picked = negative_indices[
        torch.randperm(negative_indices.numel(), device=logits.device)[:negative_count]
    ]
    selected = positive.flatten().clone()
    selected[picked] = True
    return F.binary_cross_entropy_with_logits(
        logits.flatten()[selected], targets.flatten()[selected], reduction="sum"
    )


def detection_loss(
    out, obj_t, box_t, weight, lambda_box=2.0, obj_loss="focal", ignore_iou=0.5
):
    out = out.float()
    obj_logit, pred_boxes = decode_raw(out)
    num_pos = obj_t.sum().clamp(min=1.0)
    if ignore_iou is not None and ignore_iou < 1.0:
        with torch.no_grad():
            weight = weight.clone()
            grid = out.shape[-1]
            for batch_index in range(out.shape[0]):
                ground_truth = box_t[batch_index][obj_t[batch_index] > 0.5]
                if len(ground_truth) == 0:
                    continue
                overlaps = box_iou_xywh(
                    pred_boxes[batch_index].reshape(-1, 1, 4),
                    ground_truth.unsqueeze(0),
                )
                weight[batch_index][
                    (overlaps.max(dim=1).values.reshape(grid, grid) > ignore_iou)
                    & (obj_t[batch_index] < 0.5)
                ] = 0.0
    if obj_loss == "focal":
        objectness_loss = focal_loss(obj_logit, obj_t, weight) / num_pos
    else:
        objectness_loss = sampled_bce(obj_logit, obj_t, weight) / num_pos
    positive = obj_t > 0.5
    if positive.any():
        box_loss = (1.0 - box_giou_xywh(pred_boxes[positive], box_t[positive])).mean()
    else:
        box_loss = out.sum() * 0.0
    total = objectness_loss + lambda_box * box_loss
    return total, objectness_loss.detach(), box_loss.detach()
