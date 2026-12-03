"""Detection matching and precision-recall metrics."""
from __future__ import annotations

import numpy as np

from detector.geometry import iou_one_to_many


def match_image(pred_boxes, pred_scores, gt_boxes, iou_thresh=0.5):
    ground_truth = np.asarray(gt_boxes, dtype=np.float64).reshape(-1, 4)
    order = np.argsort(-np.asarray(pred_scores), kind="stable")
    boxes = np.asarray(pred_boxes, dtype=np.float64).reshape(-1, 4)[order]
    scores = np.asarray(pred_scores, dtype=np.float64).reshape(-1)[order]
    matched = np.zeros(len(ground_truth), dtype=bool)
    true_positive = np.zeros(len(boxes), dtype=bool)
    ious = np.zeros(len(boxes))
    for index, box in enumerate(boxes):
        if len(ground_truth) == 0:
            break
        overlaps = iou_one_to_many(box, ground_truth)
        overlaps[matched] = -1
        match_index = int(np.argmax(overlaps))
        if overlaps[match_index] >= iou_thresh:
            true_positive[index] = True
            matched[match_index] = True
            ious[index] = overlaps[match_index]
    return true_positive, scores, ious, matched


def average_precision(preds, gts, iou_thresh=0.5):
    all_true_positive, all_scores = [], []
    ground_truth_count = 0
    for (pred_boxes, pred_scores), ground_truth in zip(preds, gts):
        true_positive, scores, _, _ = match_image(
            pred_boxes, pred_scores, ground_truth, iou_thresh
        )
        all_true_positive.append(true_positive)
        all_scores.append(scores)
        ground_truth_count += len(np.asarray(ground_truth).reshape(-1, 4))
    if ground_truth_count == 0:
        return {
            "ap": 0.0,
            "precision": np.array([]),
            "recall": np.array([]),
            "thresholds": np.array([]),
        }
    true_positive = (
        np.concatenate(all_true_positive) if all_true_positive else np.zeros(0, bool)
    )
    scores = np.concatenate(all_scores) if all_scores else np.zeros(0)
    order = np.argsort(-scores, kind="stable")
    true_positive, scores = true_positive[order], scores[order]
    cumulative_tp = np.cumsum(true_positive)
    cumulative_fp = np.cumsum(~true_positive)
    recall = cumulative_tp / ground_truth_count
    precision = cumulative_tp / np.maximum(cumulative_tp + cumulative_fp, 1e-9)
    recall_curve = np.concatenate([[0.0], recall, [1.0]])
    precision_curve = np.concatenate([[0.0], precision, [0.0]])
    for index in range(len(precision_curve) - 2, -1, -1):
        precision_curve[index] = max(precision_curve[index], precision_curve[index + 1])
    indices = np.where(recall_curve[1:] != recall_curve[:-1])[0]
    ap = float(
        np.sum(
            (recall_curve[indices + 1] - recall_curve[indices])
            * precision_curve[indices + 1]
        )
    )
    return {"ap": ap, "precision": precision, "recall": recall, "thresholds": scores}


def pr_at_threshold(preds, gts, conf_thresh, iou_thresh=0.5, gt_masks=None):
    true_positives = false_positives = false_negatives = 0
    matched_ious = []
    subset_total = subset_hit = 0
    for index, ((pred_boxes, pred_scores), ground_truth) in enumerate(zip(preds, gts)):
        scores = np.asarray(pred_scores).reshape(-1)
        keep = scores >= conf_thresh
        boxes = np.asarray(pred_boxes).reshape(-1, 4)[keep]
        scores = scores[keep]
        tp, _, ious, matched = match_image(boxes, scores, ground_truth, iou_thresh)
        true_positives += int(tp.sum())
        false_positives += int((~tp).sum())
        false_negatives += int((~matched).sum())
        matched_ious.extend(ious[tp])
        if gt_masks is not None:
            mask = np.asarray(gt_masks[index], dtype=bool).reshape(-1)
            subset_total += int(mask.sum())
            subset_hit += int((matched & mask).sum())
    precision = true_positives / max(true_positives + false_positives, 1)
    recall = true_positives / max(true_positives + false_negatives, 1)
    result = {
        "precision": precision,
        "recall": recall,
        "mean_iou_tp": float(np.mean(matched_ious)) if matched_ious else 0.0,
        "tp": true_positives,
        "fp": false_positives,
        "fn": false_negatives,
    }
    result["f1"] = 2 * precision * recall / max(precision + recall, 1e-9)
    if gt_masks is not None:
        result["recall_subset"] = subset_hit / max(subset_total, 1)
        result["n_subset"] = subset_total
    return result
