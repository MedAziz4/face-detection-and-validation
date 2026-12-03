"""Ajoute au manifeste les boîtes de visage renvoyées par le service personne 1."""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

import requests


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="CSV: path,label,subject_id[,face_index]")
    parser.add_argument("--output", type=Path, required=True, help="CSV manifeste avec les boîtes de visage")
    parser.add_argument("--url", default="http://127.0.0.1:8001/detect", help="URL du service de détection")
    parser.add_argument("--unresolved", type=Path, help="CSV des images sans boîte non ambiguë")
    args = parser.parse_args()

    with args.input.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or not {"path", "label", "subject_id"}.issubset(rows[0]):
        raise SystemExit("Le CSV d'entrée doit contenir path,label,subject_id et peut contenir face_index.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    unresolved_path = args.unresolved or args.output.with_name("unresolved_faces.csv")
    manifest_rows, unresolved_rows = [], []

    for row in rows:
        image_path = Path(row["path"])
        if not image_path.is_absolute():
            image_path = args.input.parent / image_path
        label, subject_id = row["label"].strip(), row["subject_id"].strip()
        if label not in {"cap", "no_cap"} or not subject_id:
            unresolved_rows.append({"path": row["path"], "reason": "label doit être cap/no_cap et subject_id non vide", "faces_found": ""})
            continue
        if not image_path.is_file():
            unresolved_rows.append({"path": row["path"], "reason": f"image absente: {image_path}", "faces_found": ""})
            continue

        try:
            with image_path.open("rb") as image_file:
                response = requests.post(args.url, files={"file": (image_path.name, image_file)}, timeout=120)
            response.raise_for_status()
            faces = response.json().get("faces", [])
        except (requests.RequestException, ValueError) as exc:
            unresolved_rows.append({"path": row["path"], "reason": f"erreur du détecteur: {exc}", "faces_found": ""})
            continue

        requested_index = row.get("face_index", "").strip()
        if requested_index:
            try:
                index = int(requested_index)
            except ValueError:
                index = -1
        else:
            index = 0 if len(faces) == 1 else -1
        if index < 0 or index >= len(faces):
            reason = "aucun visage détecté" if not faces else "plusieurs visages: vérifier l'image et renseigner face_index"
            unresolved_rows.append({"path": row["path"], "reason": reason, "faces_found": len(faces)})
            continue

        box = faces[index].get("box", [])
        if len(box) != 4:
            unresolved_rows.append({"path": row["path"], "reason": "boîte invalide renvoyée par le détecteur", "faces_found": len(faces)})
            continue
        x, y, width, height = [int(round(float(value))) for value in box]
        manifest_rows.append({
            "path": os.path.relpath(image_path, args.output.parent),
            "label": label,
            "subject_id": subject_id,
            "x": x,
            "y": y,
            "w": width,
            "h": height,
        })

    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["path", "label", "subject_id", "x", "y", "w", "h"])
        writer.writeheader()
        writer.writerows(manifest_rows)
    with unresolved_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["path", "reason", "faces_found"])
        writer.writeheader()
        writer.writerows(unresolved_rows)

    print(f"Manifeste créé: {args.output} ({len(manifest_rows)} images)")
    print(f"À vérifier: {unresolved_path} ({len(unresolved_rows)} images)")


if __name__ == "__main__":
    main()
