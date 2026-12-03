"""Optimization loop and checkpoint management for face detector training."""
from __future__ import annotations

import json
import os
import time

import numpy as np
import torch

from detector import detector_lib as D
from detector.dataset import make_loader
from detector.evaluation import evaluate, plot_history


def train(cfg, log=None):
    log = log or (lambda *args: print(*args, flush=True))
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = bool(cfg["amp"]) and device == "cuda"
    if device == "cuda":
        torch.backends.cudnn.benchmark = True
    for directory in (cfg["ckpt_dir"], cfg["out_dir"]):
        os.makedirs(directory, exist_ok=True)
    with open(os.path.join(cfg["data_dir"], "train.json")) as stream:
        train_records = json.load(stream)
    with open(os.path.join(cfg["data_dir"], "val.json")) as stream:
        val_records = json.load(stream)
    train_loader = make_loader(train_records, cfg, train=True)
    val_loader = make_loader(val_records, cfg, train=False, batch=64)

    model = D.FaceDetectorNet(cfg["width"]).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"]
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=cfg["lr"],
        total_steps=cfg["epochs"] * len(train_loader),
        pct_start=0.1,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    model_cfg = {
        "width": cfg["width"],
        "img_size": cfg["img_size"],
        "conf_thresh": 0.5,
        "box_format": "xywh pixels top-left",
        "built_from_scratch": True,
    }

    start, best, history = 0, -1.0, []
    last_path = os.path.join(cfg["ckpt_dir"], "last.pt")
    if cfg.get("resume") and os.path.exists(last_path):
        checkpoint = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["opt"])
        scaler.load_state_dict(checkpoint["scaler"])
        start, best, history = (
            checkpoint["epoch"] + 1,
            checkpoint["best_map"],
            checkpoint["history"],
        )
        remaining_steps = (cfg["epochs"] - start) * len(train_loader)
        if (
            checkpoint.get("epochs") == cfg["epochs"]
            and checkpoint.get("steps_per_epoch") == len(train_loader)
        ):
            scheduler.load_state_dict(checkpoint["sched"])
        elif remaining_steps > 0:
            scheduler = torch.optim.lr_scheduler.OneCycleLR(
                optimizer,
                max_lr=cfg["lr"] * 0.5,
                total_steps=remaining_steps,
                pct_start=0.05,
            )
        log(f"[resume] من الحقبة {start + 1}  (best mAP={best:.3f})")

    log(
        f"device={device} amp={use_amp} train={len(train_records)} val={len(val_records)} "
        f"params={D.count_params(model):,} epochs={cfg['epochs']}"
    )
    training_started = time.time()
    for epoch in range(start, cfg["epochs"]):
        epoch_started = time.time()
        model.train()
        total_sum = objectness_sum = box_sum = 0.0
        batch_count = 0
        for imgs, boxes in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            obj_t, box_t, weight = D.build_targets(
                boxes, cfg["img_size"] // D.STRIDE, cfg["img_size"]
            )
            obj_t, box_t, weight = obj_t.to(device), box_t.to(device), weight.to(device)
            with torch.autocast(
                device_type="cuda" if device == "cuda" else "cpu", enabled=use_amp
            ):
                out = model(imgs)
            loss, objectness_loss, box_loss = D.detection_loss(
                out, obj_t, box_t, weight, cfg["lambda_box"], cfg["obj_loss"]
            )
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_sum += loss.item()
            objectness_sum += objectness_loss.item()
            box_sum += box_loss.item()
            batch_count += 1

        metrics, _, _ = evaluate(model, val_loader, val_records, cfg, device)
        record = {
            "epoch": epoch + 1,
            "train_loss": total_sum / max(batch_count, 1),
            "train_obj": objectness_sum / max(batch_count, 1),
            "train_box": box_sum / max(batch_count, 1),
            "lr": optimizer.param_groups[0]["lr"],
            "time_s": time.time() - epoch_started,
            **metrics,
        }
        history.append(record)
        torch.save(
            {
                "model": model.state_dict(),
                "opt": optimizer.state_dict(),
                "sched": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "epoch": epoch,
                "best_map": max(best, metrics["map50"]),
                "history": history,
                "config": model_cfg,
                "epochs": cfg["epochs"],
                "steps_per_epoch": len(train_loader),
            },
            last_path,
        )
        if (epoch + 1) % cfg["ckpt_every"] == 0:
            D.save_checkpoint(
                os.path.join(cfg["ckpt_dir"], f"ckpt_epoch_{epoch + 1:03d}.pt"),
                model,
                {"epoch": epoch + 1, "metrics": metrics},
                model_cfg,
            )
        tag = ""
        if metrics["map50"] > best:
            best = metrics["map50"]
            D.save_checkpoint(
                os.path.join(cfg["ckpt_dir"], "best.pt"),
                model,
                {"epoch": epoch + 1, "metrics": metrics},
                model_cfg,
            )
            tag = "  <- best"
        with open(os.path.join(cfg["out_dir"], "history.json"), "w") as stream:
            json.dump(history, stream, indent=1)
        completed_epochs = epoch + 1 - start
        eta = (
            (time.time() - training_started)
            / completed_epochs
            * (cfg["epochs"] - epoch - 1)
            / 60
        )
        log(
            f"ep {epoch + 1:3d}/{cfg['epochs']} | loss {record['train_loss']:.3f} "
            f"(obj {record['train_obj']:.3f} box {record['train_box']:.3f}) | "
            f"val {metrics['val_loss']:.3f} | mAP@.5 {metrics['map50']:.3f} | "
            f"P {metrics['precision@0.5']:.2f} R {metrics['recall@0.5']:.2f} "
            f"R_large {metrics['recall_large@0.5']:.2f} | {record['time_s']:.0f}s | "
            f"ETA {eta:.1f} min{tag}"
        )
    plot_history(history, os.path.join(cfg["out_dir"], "loss_curves.png"))
    log(f"DONE. best val mAP@0.5 = {best:.3f}")
    return history
