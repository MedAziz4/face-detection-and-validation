# -*- coding: utf-8 -*-
"""
crops.py  —  الشخص 1
================================================================
تعريف واحد ومشترك لهندسة القصّ (Crop) في كل المشروع:
  - face_crop : قصّ الوجه  -> يُرسل إلى خدمة الكمامة وإلى identity.py
  - head_crop : قصّ الرأس  -> يُرسل إلى خدمة غطاء الرأس
  - jitter    : تحريك عشوائي للصندوق (للتدريب فقط)

نفس الملف يُستعمل لتوليد بيانات تدريب المصنِّفَين وأيضًا وقت التشغيل في الـ gateway،
وبذلك لا يحدث أي اختلاف بين التدريب والاستدلال (train / inference mismatch).

صيغة الصندوق الموحّدة في كل المشروع:
    box = [x, y, w, h]  بالبكسل، والأصل (0,0) في الزاوية العليا اليسرى.
الصور دائمًا بصيغة RGB (مصفوفة numpy بالشكل H x W x 3).
"""
import numpy as np

# ---------------------------------------------------------------
# الثوابت: كلها في مكان واحد فقط. إذا غيّرت HEAD_UP يجب إعادة توليد
# بيانات غطاء الرأس وإعادة تدريبه (رخيص لأن الـ backbone مجمّد).
# ---------------------------------------------------------------
FACE_MARGIN = 0.10   # هامش 10% من كل جانب حول صندوق الوجه
HEAD_UP = 0.40       # تمديد للأعلى بنسبة 40% من ارتفاع الصندوق (لإدخال القبعة)
HEAD_SIDE = 0.10     # هامش 10% يمينًا ويسارًا لقصّ الرأس
HEAD_DOWN = 0.0      # لا نمدّ للأسفل (الذقن يكفي)
JITTER_PCT = 0.10    # مقدار التحريك العشوائي الافتراضي (+/- 10%)


def _region(box, left, top, right, bottom, img_w, img_h):
    """يحوّل صندوقًا [x,y,w,h] + هوامش (نِسَب من w و h) إلى منطقة صحيحة
    [x0, y0, x1, y1] مقصوصة على حدود الصورة (clamp). x1 و y1 غير مشمولين."""
    x, y, w, h = [float(v) for v in box]
    x0 = x - left * w
    y0 = y - top * h
    x1 = x + w + right * w
    y1 = y + h + bottom * h
    # clamp: لا نخرج أبدًا عن حدود الصورة
    x0 = int(np.floor(min(max(x0, 0), img_w - 1)))
    y0 = int(np.floor(min(max(y0, 0), img_h - 1)))
    x1 = int(np.ceil(min(max(x1, 0), img_w)))
    y1 = int(np.ceil(min(max(y1, 0), img_h)))
    # نضمن بكسلًا واحدًا على الأقل حتى لا نُرجع صورة فارغة
    x1 = max(x1, x0 + 1)
    y1 = max(y1, y0 + 1)
    return [x0, y0, x1, y1]


def face_region(box, img_w, img_h):
    """منطقة قصّ الوجه: الصندوق + 10% من كل جانب."""
    m = FACE_MARGIN
    return _region(box, m, m, m, m, img_w, img_h)


def head_region(box, img_w, img_h):
    """منطقة قصّ الرأس: تمديد للأعلى بـ HEAD_UP من الارتفاع + HEAD_SIDE على الجانبين."""
    return _region(box, HEAD_SIDE, HEAD_UP, HEAD_SIDE, HEAD_DOWN, img_w, img_h)


def face_crop(img, box):
    """قصّ الوجه من صورة RGB. يُرجع نسخة RGB (H x W x 3).
    يُستعمل لخدمة الكمامة و identity (التي تعيد التحجيم إلى 160x160)."""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = face_region(box, w, h)
    return img[y0:y1, x0:x1].copy()


def head_crop(img, box):
    """قصّ الرأس من صورة RGB (الوجه + منطقة فوقه لإظهار القبعة)."""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = head_region(box, w, h)
    return img[y0:y1, x0:x1].copy()


def jitter(box, pct=JITTER_PCT, rng=None):
    """إزاحة وتحجيم عشوائي للصندوق بنسبة +/- pct (للتدريب فقط، لا يُستعمل في التشغيل).
    يحاكي أخطاء الكاشف الحقيقي حتى يتعود المصنِّف على صناديق غير مثالية."""
    rng = np.random.default_rng() if rng is None else rng
    x, y, w, h = [float(v) for v in box]
    cx, cy = x + w / 2.0, y + h / 2.0
    cx += rng.uniform(-pct, pct) * w          # إزاحة أفقية
    cy += rng.uniform(-pct, pct) * h          # إزاحة عمودية
    nw = w * rng.uniform(1.0 - pct, 1.0 + pct)  # تغيير العرض
    nh = h * rng.uniform(1.0 - pct, 1.0 + pct)  # تغيير الارتفاع
    return [cx - nw / 2.0, cy - nh / 2.0, nw, nh]


# ---------------------------------------------------------------
# تحميل الصور: التحويل من BGR إلى RGB يتم هنا فقط (مكان واحد)
# OpenCV يقرأ BGR، أما PIL والنماذج فتتوقع RGB.
# ---------------------------------------------------------------
def load_rgb(path):
    """قراءة صورة من القرص وإرجاعها RGB uint8."""
    try:
        import cv2
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(path)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    except ImportError:
        from PIL import Image
        return np.array(Image.open(path).convert("RGB"))


def bytes_to_rgb(data):
    """تحويل bytes (ملف مرفوع عبر HTTP) إلى صورة RGB uint8. يُستعمل في الخدمات."""
    try:
        import cv2
        arr = np.frombuffer(data, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("cannot decode image")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    except ImportError:
        import io
        from PIL import Image
        return np.array(Image.open(io.BytesIO(data)).convert("RGB"))
