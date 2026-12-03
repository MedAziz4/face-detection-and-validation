# -*- coding: utf-8 -*-
"""
train_detector.py  —  الشخص 1
================================================================
كل ما يخص تدريب الكاشف: قارئ البيانات (Dataset) + التكبير (augmentation) + التقييم + حلقة التدريب.
يمكن استيراده من الدفتر (للرسم واختبار الـ overfit)، أو تشغيله كسكريبت في الخلفية:
    python train_detector.py train_config.json  > outputs/train.log 2>&1 &
هكذا يبقى الدفتر حرًّا لكتابة identity.py أثناء التدريب (كما تقول الخطة).

ميزات: checkpoint كل N حقبة + last.pt للاستئناف + best.pt حسب mAP@0.5 + سجل history.json.
"""
import os
import sys
import json
import time

import numpy as np
import cv2
import torch
from torch.utils.data import Dataset, DataLoader

import crops
import detector_lib as D

cv2.setNumThreads(0)      # مهم مع DataLoader متعدد العمّال

DEFAULT_CFG = dict(
    data_dir="data", ckpt_dir="checkpoints", out_dir="outputs",
    img_size=224, width=32, batch=32, epochs=60, lr=2e-3, wd=5e-4,
    lambda_box=2.0, obj_loss="focal", ckpt_every=5, num_workers=2,
    large_face_px=40, seed=0, resume=True, amp=True,
)


def load_cfg(path="train_config.json"):
    cfg = dict(DEFAULT_CFG)
    if path and os.path.exists(path):
        with open(path) as f:
            cfg.update(json.load(f))
    return cfg


# ===============================================================
# 1) التكبير (augmentation): قلب، تغيير مقياس، قصّ، سطوع، ضبابية
# ===============================================================
def _clip_boxes(b, W, H):
    x1 = np.clip(b[:, 0], 0, W); y1 = np.clip(b[:, 1], 0, H)
    x2 = np.clip(b[:, 0] + b[:, 2], 0, W); y2 = np.clip(b[:, 1] + b[:, 3], 0, H)
    return np.stack([x1, y1, x2 - x1, y2 - y1], 1)


def augment(img, boxes, rng):
    """img: RGB uint8، boxes: (n,4) xywh. يُرجع النسخة المعدّلة. الصناديق تتحول مع الصورة."""
    boxes = np.asarray(boxes, np.float32).reshape(-1, 4).copy()
    H, W = img.shape[:2]

    # (أ) قصّ عشوائي (zoom-in): يغيّر حجم الوجوه وموقعها
    if len(boxes) and rng.random() < 0.6:
        areas = boxes[:, 2] * boxes[:, 3]
        cx = boxes[:, 0] + boxes[:, 2] / 2; cy = boxes[:, 1] + boxes[:, 3] / 2
        for _ in range(10):
            sw, sh = rng.uniform(0.55, 1.0), rng.uniform(0.55, 1.0)
            cw, ch = max(int(W * sw), 16), max(int(H * sh), 16)
            x0 = int(rng.integers(0, W - cw + 1)); y0 = int(rng.integers(0, H - ch + 1))
            inside = (cx > x0) & (cx < x0 + cw) & (cy > y0) & (cy < y0 + ch)
            if not inside.any():
                continue
            shifted = boxes - np.array([x0, y0, 0, 0], np.float32)
            clipped = _clip_boxes(shifted, cw, ch)
            vis = clipped[:, 2] * clipped[:, 3] / np.maximum(areas, 1e-6)
            # نرفض القصّ إذا قطع وجهًا داخليًا كثيرًا، أو أبقى جزءًا كبيرًا من وجه "خارجي"
            # (لأن الوجه نصف الظاهر سيُعامل كخلفية = تسمية خاطئة)
            if (vis[inside] < 0.7).any() or (vis[~inside] > 0.25).any():
                continue
            img = img[y0:y0 + ch, x0:x0 + cw]
            boxes = clipped[inside]
            break

    # (ب) تصغير (zoom-out): نضع الصورة داخل لوحة أكبر لمحاكاة شخص أبعد عن الكاميرا
    if rng.random() < 0.25:
        H, W = img.shape[:2]
        f = rng.uniform(1.0, 1.6)
        CH, CW = int(H * f), int(W * f)
        canvas = np.empty((CH, CW, 3), np.uint8)
        canvas[:] = img.reshape(-1, 3).mean(0).astype(np.uint8)
        ox = int(rng.integers(0, CW - W + 1)); oy = int(rng.integers(0, CH - H + 1))
        canvas[oy:oy + H, ox:ox + W] = img
        img = canvas
        boxes[:, 0] += ox; boxes[:, 1] += oy

    # (ج) قلب أفقي
    if rng.random() < 0.5:
        W = img.shape[1]
        img = img[:, ::-1]
        boxes[:, 0] = W - boxes[:, 0] - boxes[:, 2]

    # (د) سطوع وتباين وألوان (محاكاة إضاءة المستشفى المختلفة)
    if rng.random() < 0.8:
        x = img.astype(np.float32)
        x = x * rng.uniform(0.65, 1.35) + rng.uniform(-35, 35)
        x = x * rng.uniform(0.9, 1.1, size=3)
        img = np.clip(x, 0, 255).astype(np.uint8)
    if rng.random() < 0.08:                         # رمادي أحيانًا
        g = cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2GRAY)
        img = np.stack([g] * 3, -1)

    # (هـ) ضبابية (حركة/تركيز سيئ)
    if rng.random() < 0.2:
        k = int(rng.choice([3, 5]))
        img = cv2.GaussianBlur(np.ascontiguousarray(img), (k, k), 0)

    return np.ascontiguousarray(img), boxes


# ===============================================================
# 2) Dataset: قراءة -> (تكبير) -> letterbox 224 -> Tensor + صناديق في فضاء 224
# ===============================================================
class FaceDataset(Dataset):
    def __init__(self, records, data_dir, img_size=224, train=False):
        self.records, self.data_dir, self.img_size, self.train = records, data_dir, img_size, train

    def __len__(self):
        return len(self.records)

    def load(self, i):
        r = self.records[i]
        img = crops.load_rgb(os.path.join(self.data_dir, r["file"]))
        boxes = np.array([f["box"] for f in r["faces"]], np.float32).reshape(-1, 4)
        return img, boxes

    def __getitem__(self, i):
        img, boxes = self.load(i)
        if self.train:
            img, boxes = augment(img, boxes, np.random.default_rng())
        sq, s = D.letterbox(img, self.img_size)
        return D.to_tensor(sq), (boxes * s).astype(np.float32)


def collate(batch):
    return torch.stack([b[0] for b in batch]), [b[1] for b in batch]


def make_loader(records, cfg, train, batch=None):
    ds = FaceDataset(records, cfg["data_dir"], cfg["img_size"], train)
    nw = int(cfg.get("num_workers", 2))
    return DataLoader(ds, batch_size=batch or cfg["batch"], shuffle=train, drop_last=train and len(ds) > cfg["batch"],
                      num_workers=nw, collate_fn=collate, pin_memory=torch.cuda.is_available(),
                      persistent_workers=nw > 0)


def tensor_to_img(t):
    """Tensor (3,H,W) [0,1] -> RGB uint8 للرسم."""
    return (t.permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)


def draw(img, boxes=(), color=(0, 255, 0), scores=None, thick=2):
    img = np.ascontiguousarray(img.copy())
    for k, b in enumerate(np.asarray(boxes).reshape(-1, 4)):
        x, y, w, h = [int(round(v)) for v in b]
        cv2.rectangle(img, (x, y), (x + w, y + h), color, thick)
        if scores is not None:
            cv2.putText(img, f"{scores[k]:.2f}", (x, max(y - 3, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    return img


# ===============================================================
# 3) التقييم أثناء التدريب
# ===============================================================
def large_frontal_masks(records, img_size, large_px):
    """لكل صورة: أي الوجوه "كبيرة وأمامية" (معيار بوابة GO في الخطة)."""
    masks = []
    for r in records:
        s = img_size / max(r["w"], r["h"])
        masks.append(np.array([min(f["box"][2], f["box"][3]) * s >= large_px and int(f.get("pose", 0)) == 0
                               for f in r["faces"]], bool))
    return masks


@torch.no_grad()
def evaluate(model, loader, records, cfg, device, conf_eval=0.01):
    """يُرجع (metrics, preds, gts). preds/gts في فضاء 224 (IoU لا يتأثر بالتحجيم المنتظم)."""
    model.eval()
    preds, gts, tot, n = [], [], 0.0, 0
    for imgs, bxs in loader:
        imgs = imgs.to(device, non_blocking=True)
        out = model(imgs).float()
        obj_t, box_t, wt = D.build_targets(bxs, out.shape[-1], cfg["img_size"])
        l, _, _ = D.detection_loss(out, obj_t.to(device), box_t.to(device), wt.to(device),
                                   cfg["lambda_box"], cfg["obj_loss"])
        tot += l.item() * len(imgs); n += len(imgs)
        preds += D.postprocess(out, conf_eval, 0.5, img_size=cfg["img_size"])
        gts += list(bxs)
    ap = D.average_precision(preds, gts)["ap"]
    pr = D.pr_at_threshold(preds, gts, 0.5, gt_masks=large_frontal_masks(records, cfg["img_size"], cfg["large_face_px"]))
    m = {"val_loss": tot / max(n, 1), "map50": ap, "precision@0.5": pr["precision"],
         "recall@0.5": pr["recall"], "recall_large@0.5": pr["recall_subset"], "mean_iou": pr["mean_iou_tp"]}
    return m, preds, gts


def plot_history(history, path):
    import matplotlib
    if "ipykernel" not in sys.modules:          # في الخلفية لا توجد شاشة
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not history:
        return None
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(ep, [h["train_loss"] for h in history], label="train total")
    ax[0].plot(ep, [h["val_loss"] for h in history], label="val total")
    ax[0].set_title("Loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(ep, [h["train_obj"] for h in history], label="L_obj (focal)")
    ax[1].plot(ep, [h["train_box"] for h in history], label="L_box (1-GIoU)")
    ax[1].set_title("Train loss parts"); ax[1].set_xlabel("epoch"); ax[1].legend()
    ax[2].plot(ep, [h["map50"] for h in history], label="val mAP@0.5")
    ax[2].plot(ep, [h["recall_large@0.5"] for h in history], label="recall large frontal @0.5")
    ax[2].plot(ep, [h["precision@0.5"] for h in history], label="precision @0.5")
    ax[2].axhline(0.8, ls="--", c="gray", lw=1)
    ax[2].set_ylim(0, 1); ax[2].set_title("Validation"); ax[2].set_xlabel("epoch"); ax[2].legend()
    fig.tight_layout(); fig.savefig(path, dpi=120)
    return fig


# ===============================================================
# 4) حلقة التدريب
# ===============================================================
def train(cfg, log=None):
    log = log or (lambda *a: print(*a, flush=True))
    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = bool(cfg["amp"]) and device == "cuda"
    if device == "cuda":
        torch.backends.cudnn.benchmark = True
    for d in (cfg["ckpt_dir"], cfg["out_dir"]):
        os.makedirs(d, exist_ok=True)
    with open(os.path.join(cfg["data_dir"], "train.json")) as f:
        train_recs = json.load(f)
    with open(os.path.join(cfg["data_dir"], "val.json")) as f:
        val_recs = json.load(f)
    train_dl = make_loader(train_recs, cfg, train=True)
    val_dl = make_loader(val_recs, cfg, train=False, batch=64)

    model = D.FaceDetectorNet(cfg["width"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=cfg["epochs"] * len(train_dl),
                                                pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    model_cfg = {"width": cfg["width"], "img_size": cfg["img_size"], "conf_thresh": 0.5,
                 "box_format": "xywh pixels top-left", "built_from_scratch": True}

    start, best, history = 0, -1.0, []
    last_path = os.path.join(cfg["ckpt_dir"], "last.pt")
    if cfg.get("resume") and os.path.exists(last_path):          # استئناف بعد انقطاع
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
        start, best, history = ck["epoch"] + 1, ck["best_map"], ck["history"]
        remaining = (cfg["epochs"] - start) * len(train_dl)
        if ck.get("epochs") == cfg["epochs"] and ck.get("steps_per_epoch") == len(train_dl):
            sched.load_state_dict(ck["sched"])
        elif remaining > 0:
            # تغيّر عدد الحقب (مثلًا أردت تمديد التدريب): جدول تعلم جديد للحقب المتبقية فقط
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"] * 0.5, total_steps=remaining,
                                                        pct_start=0.05)
        log(f"[resume] من الحقبة {start + 1}  (best mAP={best:.3f})")

    log(f"device={device} amp={use_amp} train={len(train_recs)} val={len(val_recs)} "
        f"params={D.count_params(model):,} epochs={cfg['epochs']}")
    t_start = time.time()
    for epoch in range(start, cfg["epochs"]):
        t0 = time.time()
        model.train()
        s_tot = s_obj = s_box = 0.0; nb = 0
        for imgs, bxs in train_dl:
            imgs = imgs.to(device, non_blocking=True)
            obj_t, box_t, wt = D.build_targets(bxs, cfg["img_size"] // D.STRIDE, cfg["img_size"])
            obj_t, box_t, wt = obj_t.to(device), box_t.to(device), wt.to(device)
            with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", enabled=use_amp):
                out = model(imgs)
            loss, lo, lb = D.detection_loss(out, obj_t, box_t, wt, cfg["lambda_box"], cfg["obj_loss"])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(opt); scaler.update(); sched.step()
            s_tot += loss.item(); s_obj += lo.item(); s_box += lb.item(); nb += 1

        m, _, _ = evaluate(model, val_dl, val_recs, cfg, device)
        rec = {"epoch": epoch + 1, "train_loss": s_tot / max(nb, 1), "train_obj": s_obj / max(nb, 1),
               "train_box": s_box / max(nb, 1), "lr": opt.param_groups[0]["lr"], "time_s": time.time() - t0, **m}
        history.append(rec)

        # حفظ: last.pt كل حقبة (للاستئناف) + لقطة كل ckpt_every + best.pt حسب mAP
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "best_map": max(best, m["map50"]),
                    "history": history, "config": model_cfg, "epochs": cfg["epochs"],
                    "steps_per_epoch": len(train_dl)}, last_path)
        if (epoch + 1) % cfg["ckpt_every"] == 0:
            D.save_checkpoint(os.path.join(cfg["ckpt_dir"], f"ckpt_epoch_{epoch + 1:03d}.pt"), model,
                              {"epoch": epoch + 1, "metrics": m}, model_cfg)
        tag = ""
        if m["map50"] > best:
            best = m["map50"]
            D.save_checkpoint(os.path.join(cfg["ckpt_dir"], "best.pt"), model, {"epoch": epoch + 1, "metrics": m}, model_cfg)
            tag = "  <- best"
        with open(os.path.join(cfg["out_dir"], "history.json"), "w") as f:
            json.dump(history, f, indent=1)
        done = epoch + 1 - start
        eta = (time.time() - t_start) / done * (cfg["epochs"] - epoch - 1) / 60
        log(f"ep {epoch + 1:3d}/{cfg['epochs']} | loss {rec['train_loss']:.3f} (obj {rec['train_obj']:.3f} "
            f"box {rec['train_box']:.3f}) | val {m['val_loss']:.3f} | mAP@.5 {m['map50']:.3f} | "
            f"P {m['precision@0.5']:.2f} R {m['recall@0.5']:.2f} R_large {m['recall_large@0.5']:.2f} | "
            f"{rec['time_s']:.0f}s | ETA {eta:.1f} min{tag}")
    plot_history(history, os.path.join(cfg["out_dir"], "loss_curves.png"))
    log(f"DONE. best val mAP@0.5 = {best:.3f}")
    return history


if __name__ == "__main__":
    train(load_cfg(sys.argv[1] if len(sys.argv) > 1 else "train_config.json"))
