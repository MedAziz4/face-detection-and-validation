# -*- coding: utf-8 -*-
"""
identity.py  —  الشخص 1
================================================================
مطابقة الهوية: يستورده الـ gateway (الشخص 2) ويستدعي فقط:
    identify(face_crop) -> {"name": "staff_03" | "unknown", "similarity": 0.78}

الطريقة:
  - نموذج InceptionResnetV1 من facenet-pytorch (مدرَّب على VGGFace2) لاستخراج تمثيل 512 بُعدًا.
  - لا نستعمل MTCNN المدمج أبدًا: الوجوه تأتي من كاشفنا عبر crops.face_crop.
  - المعالجة كما تتوقع المكتبة: تحجيم 160x160 ثم (x - 127.5) / 128.
  - تشابه جيب التمام (cosine) مع قاعدة بيانات الموظفين المسجلين (ملف محلي .npz).
  - أفضل تطابق فوق العتبة -> الاسم، وإلا -> "unknown".

الخصوصية: التخزين محلي فقط، ويمكن حذف أي شخص بـ delete_person(name). موافقة مكتوبة لكل مسجَّل.
التثبيت:  pip install facenet-pytorch --no-deps   (بدون deps حتى لا يُخفِّض نسخة torch)
"""
import os
import json
import numpy as np

EMB_SIZE = 160                         # حجم الإدخال لـ InceptionResnetV1
DEFAULT_THRESHOLD = 0.55               # عتبة "غير معروف" المبدئية — يجب ضبطها مع المحتالين (impostors)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.environ.get(
    "STAFF_DB",
    os.path.join(PROJECT_ROOT, "data", "identity", "staff_db.npz"),
)

_model = None
_device = None
_db = None              # {"names": np.array[str], "embs": np.ndarray (N,512), "threshold": float}


# ---------------------------------------------------------------
# النموذج: يُحمَّل مرة واحدة فقط (أول استدعاء)
# ---------------------------------------------------------------
def get_model(device=None):
    global _model, _device
    if _model is None:
        import torch
        from facenet_pytorch import InceptionResnetV1      # نستورد النموذج فقط، وليس MTCNN
        _device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        _model = InceptionResnetV1(pretrained="vggface2").eval().to(_device)
    return _model


def preprocess(face_crop):
    """قصّ وجه RGB uint8 -> مصفوفة float32 (3,160,160) بالمعايرة التي تتوقعها facenet-pytorch."""
    import cv2
    face = np.asarray(face_crop)
    if face.dtype != np.uint8:
        face = np.clip(face, 0, 255).astype(np.uint8)
    if face.ndim == 2:
        face = np.stack([face] * 3, -1)
    face = cv2.resize(face, (EMB_SIZE, EMB_SIZE), interpolation=cv2.INTER_LINEAR)
    x = (face.astype(np.float32) - 127.5) / 128.0          # fixed_image_standardization
    return x.transpose(2, 0, 1)


def embed_batch(face_crops, batch_size=32):
    """قائمة قصّات وجوه RGB -> مصفوفة (N,512) مُطبَّعة (طول كل متجه = 1)."""
    import torch
    model = get_model()
    out = []
    for i in range(0, len(face_crops), batch_size):
        x = torch.from_numpy(np.stack([preprocess(f) for f in face_crops[i:i + batch_size]])).to(_device)
        with torch.no_grad():
            e = model(x).cpu().numpy().astype(np.float32)
        out.append(e)
    if not out:
        return np.zeros((0, 512), np.float32)
    e = np.concatenate(out)
    return e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9)


def embed(face_crop):
    return embed_batch([face_crop])[0]


# ---------------------------------------------------------------
# قاعدة بيانات الموظفين (محلية)
# ---------------------------------------------------------------
def _empty_db():
    return {"names": np.array([], dtype="<U64"), "embs": np.zeros((0, 512), np.float32),
            "threshold": float(os.environ.get("IDENTITY_THRESHOLD", DEFAULT_THRESHOLD))}


def load_db(path=None):
    global _db, DB_PATH
    if path:
        DB_PATH = path
    if os.path.exists(DB_PATH):
        d = np.load(DB_PATH, allow_pickle=False)
        _db = {"names": d["names"].astype("<U64"), "embs": d["embs"].astype(np.float32),
               "threshold": float(d["threshold"]) if "threshold" in d else DEFAULT_THRESHOLD}
        if "IDENTITY_THRESHOLD" in os.environ:          # متغير البيئة له الأولوية
            _db["threshold"] = float(os.environ["IDENTITY_THRESHOLD"])
    else:
        _db = _empty_db()
    return _db


def save_db(path=None):
    p = path or DB_PATH
    os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    np.savez(p, names=_get_db()["names"], embs=_db["embs"], threshold=np.float32(_db["threshold"]))
    return p


def _get_db():
    return _db if _db is not None else load_db()


def enroll(name, face_crops, save=True):
    """تسجيل موظف: عدة صور (يُفضَّل مع/بدون كمامة وقبعة). نخزن كل التمثيلات وليس المتوسط فقط،
    لأن أقصى تشابه مع أي صورة مسجَّلة أكثر تحمّلًا للكمامة والقبعة."""
    db = _get_db()
    e = embed_batch(list(face_crops))
    db["names"] = np.concatenate([db["names"], np.array([name] * len(e), dtype="<U64")])
    db["embs"] = np.concatenate([db["embs"], e]).astype(np.float32)
    if save:
        save_db()
    return len(e)


def delete_person(name, save=True):
    """حذف كل بيانات شخص (حق الحذف — الخصوصية)."""
    db = _get_db()
    keep = db["names"] != name
    removed = int((~keep).sum())
    db["names"], db["embs"] = db["names"][keep], db["embs"][keep]
    if save:
        save_db()
    return removed


def list_people():
    names, counts = np.unique(_get_db()["names"], return_counts=True)
    return dict(zip(names.tolist(), counts.tolist()))


def set_threshold(t, save=True):
    _get_db()["threshold"] = float(t)
    if save:
        save_db()


def get_threshold():
    return float(_get_db()["threshold"])


# ---------------------------------------------------------------
# الدالة الرئيسية التي يستعملها الـ gateway
# ---------------------------------------------------------------
def identify_embedding(e):
    db = _get_db()
    if len(db["embs"]) == 0:
        return {"name": "unknown", "similarity": 0.0}
    sims = db["embs"] @ e                                   # cosine (المتجهات مطبَّعة)
    best_per_name = {}
    for n, s in zip(db["names"], sims):                     # أقصى تشابه لكل شخص
        if s > best_per_name.get(n, -2.0):
            best_per_name[n] = float(s)
    name, sim = max(best_per_name.items(), key=lambda kv: kv[1])
    if sim < db["threshold"]:
        name = "unknown"
    return {"name": str(name), "similarity": round(float(sim), 4)}


def identify(face_crop):
    """face_crop: صورة RGB (من crops.face_crop). يُرجع {"name": ..., "similarity": ...}"""
    return identify_embedding(embed(face_crop))


# ---------------------------------------------------------------
# ضبط العتبة باستعمال أزواج حقيقية (نفس الشخص) وأزواج محتالين (أشخاص غير مسجلين)
# ---------------------------------------------------------------
def tune_threshold(genuine_scores, impostor_scores, max_far=0.01):
    """يختار أصغر عتبة تجعل معدل القبول الخاطئ FAR <= max_far، ويُرجع أيضًا العتبة
    التي تعظّم الدقة المتوازنة. genuine: تشابه نفس الشخص، impostor: تشابه أشخاص مختلفين."""
    g = np.asarray(genuine_scores, float); im = np.asarray(impostor_scores, float)
    cands = np.unique(np.concatenate([g, im, [DEFAULT_THRESHOLD]]))
    best_bal, t_bal = -1, DEFAULT_THRESHOLD
    t_far = None
    for t in cands:
        tar = (g >= t).mean() if len(g) else 0.0        # قبول صحيح
        far = (im >= t).mean() if len(im) else 0.0      # قبول خاطئ (خطير أمنيًا)
        bal = 0.5 * (tar + (1 - far))
        if bal > best_bal:
            best_bal, t_bal = bal, float(t)
        if t_far is None and far <= max_far:
            t_far = float(t)
    t_far = t_far if t_far is not None else float(cands.max())
    report = {"threshold_far": t_far, "tar_at_far": float((g >= t_far).mean()) if len(g) else 0.0,
              "far_at_far": float((im >= t_far).mean()) if len(im) else 0.0,
              "threshold_balanced": t_bal, "balanced_acc": float(best_bal)}
    return report


if __name__ == "__main__":
    print(json.dumps({"db": DB_PATH, "people": list_people(), "threshold": get_threshold()}, indent=2))
