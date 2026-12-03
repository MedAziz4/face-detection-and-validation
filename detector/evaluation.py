"""Validation metrics and training-history plots for the face detector."""
from __future__ import annotations

import sys

import numpy as np
import torch

from detector import detector_lib as D


def large_frontal_masks(records, img_size, large_px):
    masks = []
    for record in records:
        scale = img_size / max(record["w"], record["h"])
        masks.append(
            np.array(
                [
                    min(face["box"][2], face["box"][3]) * scale >= large_px
                    and int(face.get("pose", 0)) == 0
                    for face in record["faces"]
                ],
                bool,
            )
        )
    return masks


@torch.no_grad()
def evaluate(model, loader, records, cfg, device, conf_eval=0.01):
    model.eval()
    preds, gts, total_loss, image_count = [], [], 0.0, 0
    for imgs, boxes in loader:
        imgs = imgs.to(device, non_blocking=True)
        out = model(imgs).float()
        obj_t, box_t, weight = D.build_targets(boxes, out.shape[-1], cfg["img_size"])
        loss, _, _ = D.detection_loss(
            out,
            obj_t.to(device),
            box_t.to(device),
            weight.to(device),
            cfg["lambda_box"],
            cfg["obj_loss"],
        )
        total_loss += loss.item() * len(imgs)
        image_count += len(imgs)
        preds += D.postprocess(out, conf_eval, 0.5, img_size=cfg["img_size"])
        gts += list(boxes)
    ap = D.average_precision(preds, gts)["ap"]
    pr = D.pr_at_threshold(
        preds,
        gts,
        0.5,
        gt_masks=large_frontal_masks(records, cfg["img_size"], cfg["large_face_px"]),
    )
    metrics = {
        "val_loss": total_loss / max(image_count, 1),
        "map50": ap,
        "precision@0.5": pr["precision"],
        "recall@0.5": pr["recall"],
        "recall_large@0.5": pr["recall_subset"],
        "mean_iou": pr["mean_iou_tp"],
    }
    return metrics, preds, gts


def plot_history(history, path):
    import matplotlib

    if "ipykernel" not in sys.modules:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not history:
        return None
    epochs = [entry["epoch"] for entry in history]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(epochs, [entry["train_loss"] for entry in history], label="train total")
    axes[0].plot(epochs, [entry["val_loss"] for entry in history], label="val total")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("epoch")
    axes[0].legend()
    axes[1].plot(epochs, [entry["train_obj"] for entry in history], label="L_obj (focal)")
    axes[1].plot(epochs, [entry["train_box"] for entry in history], label="L_box (1-GIoU)")
    axes[1].set_title("Train loss parts")
    axes[1].set_xlabel("epoch")
    axes[1].legend()
    axes[2].plot(epochs, [entry["map50"] for entry in history], label="val mAP@0.5")
    axes[2].plot(
        epochs,
        [entry["recall_large@0.5"] for entry in history],
        label="recall large frontal @0.5",
    )
    axes[2].plot(
        epochs, [entry["precision@0.5"] for entry in history], label="precision @0.5"
    )
    axes[2].axhline(0.8, ls="--", c="gray", lw=1)
    axes[2].set_ylim(0, 1)
    axes[2].set_title("Validation")
    axes[2].set_xlabel("epoch")
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    return fig
