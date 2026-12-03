# -*- coding: utf-8 -*-
"""
detector_lib.py  —  الشخص 1
================================================================
كاشف وجوه مبني من الصفر (بدون أي نموذج مدرَّب مسبقًا):
  - المعمارية: CNN صغيرة أحادية المرحلة (single-stage)، خطوة كلية 16، شبكة 14x14 لصورة 224
  - المخرَج: لكل خلية 5 قيم = [objectness, tx, ty, tw, th]  -> الشكل 14 x 14 x 5
  - الخسارة: L = L_obj (focal أو BCE مع أخذ عيّنات سلبية) + lambda * L_box (GIoU)
  - المعالجة اللاحقة: عتبة ثقة ثم NMS مكتوب يدويًا (IoU > 0.5 يُحذف)
  - التقييم: IoU، الدقة/الاستدعاء (precision/recall)، mAP@0.5

يستورده: دفتر التدريب + detector_service.py (نفس المعالجة المسبقة في التدريب والتشغيل).
صيغة الصندوق: [x, y, w, h] بالبكسل، الأصل في الزاوية العليا اليسرى.
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------
# الإعدادات العامة
# ---------------------------------------------------------------
IMG_SIZE = 224          # حجم الإدخال الثابت (224 -> شبكة 14x14)
STRIDE = 16             # الخطوة الكلية للشبكة
PAD_VALUE = 114         # لون الحشو الرمادي في letterbox
FOCAL_ALPHA = 0.25
FOCAL_GAMMA = 2.0


# ===============================================================
# 1) المعالجة المسبقة: letterbox (نحافظ على نسبة الأبعاد ونحشو الباقي)
# ===============================================================
def letterbox(img, size=IMG_SIZE):
    """يحجّم صورة RGB بحيث يصبح أطول ضلع = size، ويضعها في الزاوية العليا اليسرى
    من مربع size x size مملوء باللون الرمادي. يُرجع (الصورة، scale).
    لإرجاع صندوق إلى الصورة الأصلية: box_original = box_224 / scale."""
    h, w = img.shape[:2]
    scale = size / float(max(h, w))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    try:
        import cv2
        interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        resized = cv2.resize(img, (nw, nh), interpolation=interp)
    except ImportError:
        # Pillow keeps local inference usable when OpenCV is absent.
        from PIL import Image
        resample = Image.Resampling.BOX if scale < 1 else Image.Resampling.BILINEAR
        resized = np.asarray(Image.fromarray(img).resize((nw, nh), resample=resample))
    canvas = np.full((size, size, 3), PAD_VALUE, dtype=np.uint8)
    canvas[:nh, :nw] = resized
    return canvas, scale


def to_tensor(img_sq):
    """صورة RGB uint8 (HxWx3) -> Tensor بالشكل (3,H,W) وقيم بين 0 و 1.
    نفس الدالة في التدريب والتشغيل."""
    return torch.from_numpy(np.ascontiguousarray(img_sq)).permute(2, 0, 1).float().div_(255.0)


# ===============================================================
# 2) المعمارية: CNN صغيرة من الصفر
# ===============================================================
def conv_bn_relu(cin, cout, stride=1, dilation=1):
    """كتلة أساسية: Conv 3x3 + BatchNorm + ReLU"""
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride=stride, padding=dilation, dilation=dilation, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class FaceDetectorNet(nn.Module):
    """5 كتل Conv+BN+ReLU (كل كتلة = طبقتا التفاف) ثم رأس 1x1 يعطي 5 قنوات.
    224 -> 112 -> 56 -> 28 -> 14 (الخطوة الكلية 16).
    الكتلة الأخيرة تستعمل dilation لتكبير مجال الرؤية (receptive field) حتى ترى
    الخلية وجهًا كبيرًا كاملًا (وجوه الباب كبيرة)."""

    def __init__(self, width=32):
        super().__init__()
        c0, c1, c2, c3 = width, width * 2, width * 4, width * 8    # 32, 64, 128, 256
        self.block1 = nn.Sequential(conv_bn_relu(3, c0, 2), conv_bn_relu(c0, c0))     # 112
        self.block2 = nn.Sequential(conv_bn_relu(c0, c1, 2), conv_bn_relu(c1, c1))    # 56
        self.block3 = nn.Sequential(conv_bn_relu(c1, c2, 2), conv_bn_relu(c2, c2))    # 28
        self.block4 = nn.Sequential(conv_bn_relu(c2, c3, 2), conv_bn_relu(c3, c3))    # 14
        self.block5 = nn.Sequential(conv_bn_relu(c3, c3, dilation=2),
                                    conv_bn_relu(c3, c3, dilation=4))                 # 14 (سياق أوسع)
        self.head = nn.Conv2d(c3, 5, kernel_size=1)   # [obj, tx, ty, tw, th] لكل خلية
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)
        # حيلة RetinaNet: نبدأ باحتمال 1% للـ objectness لأن أغلب الخلايا خلفية
        with torch.no_grad():
            self.head.bias[0] = -math.log((1 - 0.01) / 0.01)
            # نبدأ بحجم صندوق ~ 25% من الصورة بدل 50%
            self.head.bias[3] = math.log(0.25 / 0.75)
            self.head.bias[4] = math.log(0.25 / 0.75)

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        return self.head(x)     # (B, 5, 14, 14)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


# ===============================================================
# 3) فكّ المخرجات (decode): من (B,5,G,G) إلى صناديق بالبكسل
# ===============================================================
def decode_raw(out, img_size=IMG_SIZE):
    """out: (B,5,G,G) -> (obj_logit (B,G,G), boxes (B,G,G,4) بصيغة xywh في فضاء 224).
    مركز الصندوق داخل خليته: cx = (j + sigmoid(tx)) * stride
    العرض/الارتفاع كنسبة من الصورة: w = sigmoid(tw) * img_size  (مستقر، لا ينفجر)."""
    B, _, G, G2 = out.shape
    stride = img_size / G
    gy, gx = torch.meshgrid(torch.arange(G, device=out.device),
                            torch.arange(G2, device=out.device), indexing="ij")
    obj_logit = out[:, 0]
    cx = (gx + torch.sigmoid(out[:, 1])) * stride
    cy = (gy + torch.sigmoid(out[:, 2])) * stride
    w = torch.sigmoid(out[:, 3]) * img_size
    h = torch.sigmoid(out[:, 4]) * img_size
    boxes = torch.stack([cx - w / 2, cy - h / 2, w, h], dim=-1)
    return obj_logit, boxes


# ===============================================================
# 4) IoU و GIoU (Torch، عنصرًا بعنصر) + IoU بـ numpy للـ NMS والتقييم
# ===============================================================
def _xyxy(b):
    return b[..., 0], b[..., 1], b[..., 0] + b[..., 2], b[..., 1] + b[..., 3]


def box_iou_xywh(a, b, eps=1e-7):
    """IoU عنصرًا بعنصر بين صناديق a و b (Tensors بالشكل (...,4) بصيغة xywh)."""
    ax1, ay1, ax2, ay2 = _xyxy(a)
    bx1, by1, bx2, by2 = _xyxy(b)
    iw = (torch.min(ax2, bx2) - torch.max(ax1, bx1)).clamp(min=0)
    ih = (torch.min(ay2, by2) - torch.max(ay1, by1)).clamp(min=0)
    inter = iw * ih
    union = a[..., 2].clamp(min=0) * a[..., 3].clamp(min=0) + b[..., 2].clamp(min=0) * b[..., 3].clamp(min=0) - inter
    return inter / (union + eps)


def box_giou_xywh(a, b, eps=1e-7):
    """GIoU = IoU - (C - U) / C  حيث C مساحة أصغر صندوق يحيط بالاثنين.
    ميزته: يعطي تدرّجًا مفيدًا حتى عندما لا يتقاطع الصندوقان، ولا يتأثر بالمقياس."""
    ax1, ay1, ax2, ay2 = _xyxy(a)
    bx1, by1, bx2, by2 = _xyxy(b)
    iw = (torch.min(ax2, bx2) - torch.max(ax1, bx1)).clamp(min=0)
    ih = (torch.min(ay2, by2) - torch.max(ay1, by1)).clamp(min=0)
    inter = iw * ih
    union = a[..., 2] * a[..., 3] + b[..., 2] * b[..., 3] - inter
    iou = inter / (union + eps)
    cw = torch.max(ax2, bx2) - torch.min(ax1, bx1)
    ch = torch.max(ay2, by2) - torch.min(ay1, by1)
    c_area = cw * ch + eps
    return iou - (c_area - union) / c_area


def iou_one_to_many(box, boxes):
    """numpy: IoU بين صندوق واحد (4,) ومجموعة صناديق (N,4) بصيغة xywh."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[0] + box[2], boxes[:, 0] + boxes[:, 2])
    y2 = np.minimum(box[1] + box[3], boxes[:, 1] + boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    union = box[2] * box[3] + boxes[:, 2] * boxes[:, 3] - inter
    return inter / np.maximum(union, 1e-9)


# ===============================================================
# 5) NMS مكتوب يدويًا
# ===============================================================
def nms(boxes, scores, iou_thresh=0.5):
    """Non-Maximum Suppression يدوي.
    نرتّب حسب الثقة، نحتفظ بالأفضل، ونحذف كل صندوق يتقاطع معه بـ IoU > iou_thresh،
    ثم نكرر. يُرجع فهارس الصناديق المحتفَظ بها (مرتبة حسب الثقة)."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    order = np.argsort(-scores, kind="stable")
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        ious = iou_one_to_many(boxes[i], boxes[order[1:]])
        order = order[1:][ious <= iou_thresh]     # نحذف ما فوق العتبة
    return keep


# ===============================================================
# 6) إسناد الأهداف (target assignment)
# ===============================================================
def build_targets(boxes_list, grid, img_size=IMG_SIZE, ignore_neighbors=False):
    """لكل وجه حقيقي: الخلية التي تحتوي مركزه = خلية موجبة (obj=1) وهدفها الصندوق.
    باقي الخلايا سلبية (خلفية). خيار ignore_neighbors=True يتجاهل الجيران 3x3 (غير مستعمل افتراضيًا:
    نستعمل بدلًا منه التجاهل حسب IoU داخل detection_loss، كما في YOLOv3).
    boxes_list: قائمة بطول B، كل عنصر مصفوفة (n,4) xywh في فضاء 224.
    يُرجع obj_t (B,G,G)، box_t (B,G,G,4)، weight (B,G,G)."""
    B = len(boxes_list)
    stride = img_size / grid
    obj_t = torch.zeros(B, grid, grid)
    box_t = torch.zeros(B, grid, grid, 4)
    weight = torch.ones(B, grid, grid)
    for b, boxes in enumerate(boxes_list):
        boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        if len(boxes) == 0:
            continue
        # الأصغر أولًا: إذا وقع وجهان في نفس الخلية يبقى الأكبر
        boxes = boxes[np.argsort(boxes[:, 2] * boxes[:, 3])]
        cells = []
        for x, y, w, h in boxes:
            gi = int(np.clip((x + w / 2) // stride, 0, grid - 1))
            gj = int(np.clip((y + h / 2) // stride, 0, grid - 1))
            cells.append((gj, gi))
            if ignore_neighbors:
                weight[b, max(gj - 1, 0):gj + 2, max(gi - 1, 0):gi + 2] = 0.0
        for (gj, gi), bx in zip(cells, boxes):          # الموجبات بعد التجاهل
            obj_t[b, gj, gi] = 1.0
            box_t[b, gj, gi] = torch.from_numpy(bx)
            weight[b, gj, gi] = 1.0
    return obj_t, box_t, weight


# ===============================================================
# 7) دوال الخسارة
# ===============================================================
def focal_loss(logits, targets, weight, alpha=FOCAL_ALPHA, gamma=FOCAL_GAMMA):
    """Focal loss (مجموع): يقلل وزن الأمثلة السهلة (الخلفية الواضحة) التي تسيطر على BCE العادي."""
    p = torch.sigmoid(logits)
    ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_t = p * targets + (1 - p) * (1 - targets)
    a_t = alpha * targets + (1 - alpha) * (1 - targets)
    return (a_t * (1 - p_t) ** gamma * ce * weight).sum()


def sampled_bce(logits, targets, weight, neg_ratio=3):
    """البديل: BCE على كل الموجبات + عيّنة عشوائية من السلبيات (neg_ratio لكل موجب)."""
    pos = (targets > 0.5) & (weight > 0)
    neg = (targets < 0.5) & (weight > 0)
    n_pos = int(pos.sum().item())
    n_neg = min(int(neg.sum().item()), max(neg_ratio * max(n_pos, 1), 16))
    neg_idx = torch.nonzero(neg.flatten()).squeeze(1)
    pick = neg_idx[torch.randperm(neg_idx.numel(), device=logits.device)[:n_neg]]
    mask = pos.flatten().clone()
    mask[pick] = True
    return F.binary_cross_entropy_with_logits(logits.flatten()[mask], targets.flatten()[mask],
                                              reduction="sum")


def detection_loss(out, obj_t, box_t, weight, lambda_box=2.0, obj_loss="focal", ignore_iou=0.5):
    """L = L_obj + lambda * L_box
    L_obj: focal (أو BCE مع أخذ عيّنات) على كل الخلايا غير المتجاهلة، مقسومة على عدد الموجبات.
    L_box: متوسط (1 - GIoU) على الخلايا الموجبة فقط.
    ignore_iou: خلية سلبية صندوقها المتوقع يغطي وجهًا حقيقيًا بـ IoU > 0.5 لا نعاقبها
    (هي نسخة مكررة جيدة من نفس الوجه وسيحذفها NMS) — نفس فكرة YOLOv3."""
    out = out.float()                     # الخسارة دائمًا بدقة float32 (حتى مع AMP)
    obj_logit, pred_boxes = decode_raw(out)
    num_pos = obj_t.sum().clamp(min=1.0)
    if ignore_iou is not None and ignore_iou < 1.0:
        with torch.no_grad():
            weight = weight.clone()
            G = out.shape[-1]
            for b in range(out.shape[0]):
                g = box_t[b][obj_t[b] > 0.5]                       # الوجوه الحقيقية في الصورة b
                if len(g) == 0:
                    continue
                iou = box_iou_xywh(pred_boxes[b].reshape(-1, 1, 4), g.unsqueeze(0)).max(dim=1).values
                weight[b][(iou.reshape(G, G) > ignore_iou) & (obj_t[b] < 0.5)] = 0.0
    if obj_loss == "focal":
        l_obj = focal_loss(obj_logit, obj_t, weight) / num_pos
    else:
        l_obj = sampled_bce(obj_logit, obj_t, weight) / num_pos
    pos = obj_t > 0.5
    if pos.any():
        l_box = (1.0 - box_giou_xywh(pred_boxes[pos], box_t[pos])).mean()
    else:
        l_box = out.sum() * 0.0
    total = l_obj + lambda_box * l_box
    return total, l_obj.detach(), l_box.detach()


# ===============================================================
# 8) الاستدلال
# ===============================================================
@torch.no_grad()
def predict_batch(model, imgs, conf_thresh=0.5, iou_thresh=0.5, max_det=20, img_size=IMG_SIZE):
    """imgs: Tensor (B,3,S,S). يُرجع قائمة [(boxes (n,4) numpy في فضاء S، scores (n,))]."""
    return postprocess(model(imgs), conf_thresh, iou_thresh, max_det, img_size)


@torch.no_grad()
def postprocess(out, conf_thresh=0.5, iou_thresh=0.5, max_det=20, img_size=IMG_SIZE):
    """مخرجات الشبكة الخام (B,5,G,G) -> عتبة ثقة + NMS لكل صورة."""
    out = out.float()
    obj_logit, boxes = decode_raw(out, img_size)
    scores = torch.sigmoid(obj_logit)
    results = []
    for b in range(out.shape[0]):
        s = scores[b].flatten().cpu().numpy()
        bx = boxes[b].reshape(-1, 4).cpu().numpy()
        m = s >= conf_thresh
        s, bx = s[m], bx[m]
        if len(s):
            # قصّ الصناديق على حدود المربع
            x1 = np.clip(bx[:, 0], 0, img_size); y1 = np.clip(bx[:, 1], 0, img_size)
            x2 = np.clip(bx[:, 0] + bx[:, 2], 0, img_size); y2 = np.clip(bx[:, 1] + bx[:, 3], 0, img_size)
            bx = np.stack([x1, y1, x2 - x1, y2 - y1], 1)
            ok = (bx[:, 2] > 1) & (bx[:, 3] > 1)
            bx, s = bx[ok], s[ok]
            keep = nms(bx, s, iou_thresh)[:max_det]
            bx, s = bx[keep], s[keep]
        results.append((bx.reshape(-1, 4), s.reshape(-1)))
    return results


def detect(model, img_rgb, conf_thresh=0.5, iou_thresh=0.5, device="cpu", img_size=IMG_SIZE):
    """كشف الوجوه في صورة RGB بأي حجم. يُرجع قائمة بصيغة العقد:
    [{"box": [x, y, w, h], "score": 0.93}, ...] بالبكسل في الصورة الأصلية."""
    H, W = img_rgb.shape[:2]
    sq, scale = letterbox(img_rgb, img_size)
    x = to_tensor(sq).unsqueeze(0).to(device)
    boxes, scores = predict_batch(model, x, conf_thresh, iou_thresh, img_size=img_size)[0]
    faces = []
    for (x0, y0, w, h), s in zip(boxes, scores):
        x0, y0, w, h = x0 / scale, y0 / scale, w / scale, h / scale     # العودة للصورة الأصلية
        x1, y1 = min(x0 + w, W), min(y0 + h, H)
        x0, y0 = max(x0, 0.0), max(y0, 0.0)
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue
        faces.append({"box": [round(float(x0), 1), round(float(y0), 1),
                              round(float(x1 - x0), 1), round(float(y1 - y0), 1)],
                      "score": round(float(s), 4)})
    return faces


def save_checkpoint(path, model, extra=None, config=None):
    d = {"model": model.state_dict(), "config": config or {}}
    if extra:
        d.update(extra)
    torch.save(d, path)


def load_detector(path, device="cpu"):
    """تحميل الكاشف من checkpoint. يُرجع (model, config)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    model = FaceDetectorNet(width=cfg.get("width", 32))
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return model, cfg


# ===============================================================
# 9) التقييم: AP@0.5 (VOC all-point)، Precision/Recall، متوسط IoU
# ===============================================================
def match_image(pred_boxes, pred_scores, gt_boxes, iou_thresh=0.5):
    """مطابقة جشعة حسب الثقة: كل وجه حقيقي يُطابَق مرة واحدة فقط.
    يُرجع: tp_flags لكل كشف (بترتيب الثقة)، scores مرتبة، ious، gt_matched."""
    gt = np.asarray(gt_boxes, dtype=np.float64).reshape(-1, 4)
    order = np.argsort(-np.asarray(pred_scores), kind="stable")
    pb = np.asarray(pred_boxes, dtype=np.float64).reshape(-1, 4)[order]
    ps = np.asarray(pred_scores, dtype=np.float64).reshape(-1)[order]
    matched = np.zeros(len(gt), dtype=bool)
    tp = np.zeros(len(pb), dtype=bool)
    ious = np.zeros(len(pb))
    for k, b in enumerate(pb):
        if len(gt) == 0:
            break
        iou = iou_one_to_many(b, gt)
        iou[matched] = -1                       # الوجوه المطابَقة سابقًا لا تُحسب مرتين
        j = int(np.argmax(iou))
        if iou[j] >= iou_thresh:
            tp[k] = True; matched[j] = True; ious[k] = iou[j]
    return tp, ps, ious, matched


def average_precision(preds, gts, iou_thresh=0.5):
    """preds: قائمة [(boxes, scores)] لكل صورة، gts: قائمة مصفوفات (n,4).
    يُرجع dict فيه ap و منحنى precision/recall و العتبات."""
    all_tp, all_s = [], []
    n_gt = 0
    for (pb, ps), g in zip(preds, gts):
        tp, s, _, _ = match_image(pb, ps, g, iou_thresh)
        all_tp.append(tp); all_s.append(s); n_gt += len(np.asarray(g).reshape(-1, 4))
    if n_gt == 0:
        return {"ap": 0.0, "precision": np.array([]), "recall": np.array([]), "thresholds": np.array([])}
    tp = np.concatenate(all_tp) if all_tp else np.zeros(0, bool)
    s = np.concatenate(all_s) if all_s else np.zeros(0)
    order = np.argsort(-s, kind="stable")
    tp, s = tp[order], s[order]
    ctp = np.cumsum(tp); cfp = np.cumsum(~tp)
    recall = ctp / n_gt
    precision = ctp / np.maximum(ctp + cfp, 1e-9)
    # VOC all-point interpolation
    mrec = np.concatenate([[0.0], recall, [1.0]])
    mpre = np.concatenate([[0.0], precision, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    return {"ap": ap, "precision": precision, "recall": recall, "thresholds": s}


def pr_at_threshold(preds, gts, conf_thresh, iou_thresh=0.5, gt_masks=None):
    """الدقة والاستدعاء ومتوسط IoU عند عتبة ثقة محددة.
    gt_masks (اختياري): لكل صورة مصفوفة bool تحدد مجموعة جزئية من الوجوه (مثلًا: الكبيرة الأمامية)
    لحساب recall_subset عليها فقط."""
    TP = FP = FN = 0
    ious_tp = []
    sub_tot = sub_hit = 0
    for k, ((pb, ps), g) in enumerate(zip(preds, gts)):
        ps = np.asarray(ps).reshape(-1)
        keep = ps >= conf_thresh
        pb = np.asarray(pb).reshape(-1, 4)[keep]; ps = ps[keep]
        tp, _, ious, matched = match_image(pb, ps, g, iou_thresh)
        TP += int(tp.sum()); FP += int((~tp).sum()); FN += int((~matched).sum())
        ious_tp += list(ious[tp])
        if gt_masks is not None:
            m = np.asarray(gt_masks[k], dtype=bool).reshape(-1)
            sub_tot += int(m.sum()); sub_hit += int((matched & m).sum())
    res = {"precision": TP / max(TP + FP, 1), "recall": TP / max(TP + FN, 1),
           "mean_iou_tp": float(np.mean(ious_tp)) if ious_tp else 0.0,
           "tp": TP, "fp": FP, "fn": FN}
    res["f1"] = 2 * res["precision"] * res["recall"] / max(res["precision"] + res["recall"], 1e-9)
    if gt_masks is not None:
        res["recall_subset"] = sub_hit / max(sub_tot, 1)
        res["n_subset"] = sub_tot
    return res
