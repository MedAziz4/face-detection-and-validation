# -*- coding: utf-8 -*-
"""اختبارات وحدة للكاشف على صناديق معروفة النتيجة: IoU، GIoU، NMS، إسناد الأهداف، شكل المخرج، AP.
التشغيل:  python test_detector.py"""
import numpy as np
import torch
from detector import detector_lib as D


def test_iou_known():
    a = torch.tensor([[0., 0., 10., 10.]])
    # نفس الصندوق -> 1
    assert torch.allclose(D.box_iou_xywh(a, a), torch.tensor([1.0]), atol=1e-5)
    # نصف متداخل: تقاطع 50، اتحاد 150 -> 1/3
    b = torch.tensor([[5., 0., 10., 10.]])
    assert torch.allclose(D.box_iou_xywh(a, b), torch.tensor([1 / 3]), atol=1e-5)
    # غير متداخل -> 0
    c = torch.tensor([[20., 20., 5., 5.]])
    assert torch.allclose(D.box_iou_xywh(a, c), torch.tensor([0.0]), atol=1e-6)
    # numpy نفس النتيجة
    assert np.allclose(D.iou_one_to_many(np.array([0, 0, 10, 10.]), np.array([[5, 0, 10, 10.]])), [1 / 3])


def test_giou_known():
    a = torch.tensor([[0., 0., 10., 10.]])
    assert torch.allclose(D.box_giou_xywh(a, a), torch.tensor([1.0]), atol=1e-5)
    # صندوقان منفصلان: IoU=0، المحيط C = 20x10 = 200، U = 200 -> GIoU = 0 - 0/200 = 0
    b = torch.tensor([[10., 0., 10., 10.]])
    assert torch.allclose(D.box_giou_xywh(a, b), torch.tensor([0.0]), atol=1e-5)
    # بعيدان: C = 30x10 = 300، U = 200 -> GIoU = -(100/300) = -1/3 (تدرّج مفيد رغم IoU=0)
    c = torch.tensor([[20., 0., 10., 10.]])
    assert torch.allclose(D.box_giou_xywh(a, c), torch.tensor([-1 / 3]), atol=1e-5)
    # التدرّج موجود حتى بدون تقاطع
    p = torch.tensor([[20., 0., 10., 10.]], requires_grad=True)
    (1 - D.box_giou_xywh(p, a)).sum().backward()
    assert p.grad.abs().sum() > 0


def test_nms_known():
    boxes = np.array([[0, 0, 10, 10],      # 0: الأفضل
                      [1, 1, 10, 10],      # 1: يتداخل كثيرًا مع 0 -> يُحذف
                      [50, 50, 10, 10],    # 2: بعيد -> يبقى
                      [0, 0, 10, 20]],     # 3: IoU مع 0 = 0.5 بالضبط -> يبقى (نحذف فقط ما فوق 0.5)
                     dtype=float)
    scores = np.array([0.9, 0.8, 0.7, 0.6])
    assert D.nms(boxes, scores, 0.5) == [0, 2, 3]
    assert D.nms(boxes, scores, 0.4) == [0, 2]
    assert D.nms(np.zeros((0, 4)), np.zeros(0)) == []


def test_targets_and_shapes():
    model = D.FaceDetectorNet()
    out = model(torch.zeros(2, 3, 224, 224))
    assert out.shape == (2, 5, 14, 14), out.shape          # 14 x 14 x 5
    obj_logit, boxes = D.decode_raw(out)
    assert obj_logit.shape == (2, 14, 14) and boxes.shape == (2, 14, 14, 4)
    # وجه مركزه (40, 72) -> الخلية (gj=4, gi=2) لأن الخطوة 16
    obj_t, box_t, w = D.build_targets([np.array([[20, 52, 40, 40.]]), np.zeros((0, 4))], grid=14)
    assert obj_t[0, 4, 2] == 1 and obj_t.sum() == 1
    assert torch.allclose(box_t[0, 4, 2], torch.tensor([20, 52, 40, 40.]))
    assert w.min() == 1                                               # افتراضيًا لا تجاهل
    _, _, w2 = D.build_targets([np.array([[20, 52, 40, 40.]])], grid=14, ignore_neighbors=True)
    assert w2[0, 4, 2] == 1 and w2[0, 3, 1] == 0 and w2[0, 0, 0] == 1  # الجيران متجاهَلة عند الطلب
    loss, lo, lb = D.detection_loss(out, obj_t, box_t, w)
    assert torch.isfinite(loss)


def test_ap_perfect_and_empty():
    gts = [np.array([[0, 0, 10, 10.]]), np.array([[5, 5, 20, 20.]])]
    preds = [(np.array([[0, 0, 10, 10.]]), np.array([0.9])), (np.array([[5, 5, 20, 20.]]), np.array([0.8]))]
    assert abs(D.average_precision(preds, gts)["ap"] - 1.0) < 1e-6
    empty = [(np.zeros((0, 4)), np.zeros(0))] * 2
    assert D.average_precision(empty, gts)["ap"] == 0.0
    r = D.pr_at_threshold(preds, gts, 0.5)
    assert r["precision"] == 1.0 and r["recall"] == 1.0


if __name__ == "__main__":
    for t in [test_iou_known, test_giou_known, test_nms_known, test_targets_and_shapes, test_ap_perfect_and_empty]:
        t(); print("OK ", t.__name__)
    print("detector_lib: كل الاختبارات نجحت ✅")
