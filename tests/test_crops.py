# -*- coding: utf-8 -*-
"""اختبارات وحدة لـ crops.py (3 اختبارات مطلوبة في الخطة: clamping، تمديد 40%، مدى jitter).
التشغيل:  python test_crops.py   أو   pytest test_crops.py"""
import numpy as np
import crops


def test_clamping():
    # صندوق يخرج جزئيًا عن حدود صورة 100x100 -> المنطقة يجب أن تبقى داخل الصورة
    img = np.zeros((100, 100, 3), np.uint8)
    for box in ([-20, -20, 50, 50], [80, 80, 50, 50], [0, 0, 100, 100], [95, 2, 30, 30]):
        for fn in (crops.face_region, crops.head_region):
            x0, y0, x1, y1 = fn(box, 100, 100)
            assert 0 <= x0 < x1 <= 100 and 0 <= y0 < y1 <= 100, (fn.__name__, box, (x0, y0, x1, y1))
        fc, hc = crops.face_crop(img, box), crops.head_crop(img, box)
        assert fc.size > 0 and hc.size > 0 and fc.shape[2] == 3
    # الصندوق في الزاوية العليا: قصّ الرأس لا يمكن أن يبدأ فوق y=0
    assert crops.head_region([10, 5, 40, 40], 100, 100)[1] == 0


def test_head_extension_40pct():
    # صندوق 50x50 في (100,100) داخل صورة كبيرة -> الأعلى يمتد 20 بكسل (40% من 50)
    x0, y0, x1, y1 = crops.head_region([100, 100, 50, 50], 1000, 1000)
    assert y0 == 100 - int(0.40 * 50), y0       # 80
    assert x0 == 100 - int(0.10 * 50), x0       # 95  (هامش 10% على الجانب)
    assert x1 == 150 + int(0.10 * 50), x1       # 155
    assert y1 == 150, y1                        # لا تمديد للأسفل
    # قصّ الوجه: 10% من كل جانب
    assert crops.face_region([100, 100, 50, 50], 1000, 1000) == [95, 95, 155, 155]
    # الثابت موجود في مكان واحد ويُستعمل فعلًا
    assert abs(crops.HEAD_UP - 0.40) < 1e-9


def test_jitter_range():
    rng = np.random.default_rng(0)
    box = [100.0, 200.0, 80.0, 60.0]
    cx0, cy0 = 140.0, 230.0
    for _ in range(2000):
        x, y, w, h = crops.jitter(box, pct=0.10, rng=rng)
        assert 0.9 * 80 - 1e-6 <= w <= 1.1 * 80 + 1e-6
        assert 0.9 * 60 - 1e-6 <= h <= 1.1 * 60 + 1e-6
        assert abs((x + w / 2) - cx0) <= 0.10 * 80 + 1e-6
        assert abs((y + h / 2) - cy0) <= 0.10 * 60 + 1e-6


if __name__ == "__main__":
    test_clamping(); print("OK  test_clamping")
    test_head_extension_40pct(); print("OK  test_head_extension_40pct")
    test_jitter_range(); print("OK  test_jitter_range")
    print("crops.py: كل الاختبارات نجحت ✅")
