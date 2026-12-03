"""Prépare face_crop (A) et head_crop (B) avec le crops.py partagé."""
from __future__ import annotations
import argparse, csv, importlib, random, shutil, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image

SEED = 37
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--crops-module", default="crops")
    p.add_argument("--replace", action="store_true")
    a = p.parse_args()
    cropper = importlib.import_module(a.crops_module)
    if not all(callable(getattr(cropper, name, None)) for name in ("face_crop", "head_crop", "jitter")):
        raise SystemExit("Le module crops.py doit exposer face_crop, head_crop et jitter.")
    random.seed(SEED)
    with a.manifest.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    need = {"path", "label", "subject_id", "x", "y", "w", "h"}
    if not rows or not need.issubset(rows[0]):
        raise SystemExit(f"CSV requis: {sorted(need)}")
    if any(r["label"] not in {"cap", "no_cap"} for r in rows):
        raise SystemExit("Les labels autorisés sont cap et no_cap.")
    classes = defaultdict(list)
    people = defaultdict(list)
    for r in rows:
        classes[r["label"]].append(r)
        people[r["subject_id"]].append(r)
    if min(len(classes["cap"]), len(classes["no_cap"])) < 20:
        raise SystemExit("Ajouter au moins 20 images par classe pour un split exploratoire.")
    ids = sorted(people)
    random.Random(SEED).shuffle(ids)
    n = len(ids)
    partitions = {sid: "train" if i < int(.70*n) else "validation" if i < int(.85*n) else "test" for i, sid in enumerate(ids)}
    if any(not any(r["label"] == cls and partitions[r["subject_id"]] == part for r in rows)
           for cls in ("cap", "no_cap") for part in ("train", "validation", "test")):
        raise SystemExit("Split par personne incomplet. Ajouter des sujets avec les deux classes.")
    if a.output.exists():
        if not a.replace: raise SystemExit("Sortie existe; passer --replace pour la régénérer.")
        shutil.rmtree(a.output)
    a.output.mkdir(parents=True)
    with (a.output / "split.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path", "label", "subject_id", "split"])
        w.writeheader()
        for r in rows: w.writerow({"path": r["path"], "label": r["label"], "subject_id": r["subject_id"], "split": partitions[r["subject_id"]]})
    for i, r in enumerate(rows):
        src = Path(r["path"])
        if not src.is_absolute(): src = a.manifest.parent / src
        if not src.is_file(): raise SystemExit(f"Image absente: {src}")
        with Image.open(src) as im:
            rgb = np.asarray(im.convert("RGB"))
            box = [int(float(r[k])) for k in ("x", "y", "w", "h")]
        split = partitions[r["subject_id"]]
        crop_box = cropper.jitter(box, pct=0.10) if split == "train" else box
        face, head = cropper.face_crop(rgb, crop_box), cropper.head_crop(rgb, crop_box)
        name = f"{i:06d}.jpg"
        for variant, crop in (("A", face), ("B", head)):
            target = a.output / f"variant_{variant}" / split / r["label"] / name
            target.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(crop).convert("RGB").save(target, quality=95)
    print(f"Crops générés dans {a.output}; split identique pour A et B.")

if __name__ == "__main__": main()
