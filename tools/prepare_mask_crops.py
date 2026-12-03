"""Create deterministic, subject-separated mask face-crop datasets from a manifest."""
from __future__ import annotations

import argparse
import csv
import random
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LABELS = ("mask", "no_mask")
SEED = 37


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()

    import sys

    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    import crops

    if not all(callable(getattr(crops, name, None)) for name in ("face_crop", "jitter")):
        parser.error("The shared crops module must expose face_crop and jitter.")

    manifest = args.manifest.resolve()
    output = args.output.resolve()
    if output == manifest.parent or output in manifest.parent.parents:
        parser.error("Output must not be the manifest directory or one of its parents.")
    if not manifest.is_file():
        parser.error(f"Manifest not found: {manifest}")

    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    required = {"path", "label", "subject_id", "x", "y", "w", "h"}
    if not rows or not required.issubset(rows[0]):
        parser.error(f"Manifest must contain these columns: {', '.join(sorted(required))}")
    if any(row["label"] not in LABELS for row in rows):
        parser.error(f"Labels must be exactly {', '.join(LABELS)}.")
    if any(not row["subject_id"].strip() for row in rows):
        parser.error("Every row must have a non-empty subject_id.")

    class_rows: dict[str, list[dict[str, str]]] = defaultdict(list)
    subject_rows: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        class_rows[row["label"]].append(row)
        subject_rows[row["subject_id"]].append(row)
    if min(len(class_rows[label]) for label in LABELS) < 20:
        parser.error("Add at least 20 images per class for an exploratory split.")

    subject_ids = sorted(subject_rows)
    random.Random(SEED).shuffle(subject_ids)
    subject_split = {
        subject_id: (
            "train" if index < int(0.70 * len(subject_ids))
            else "validation" if index < int(0.85 * len(subject_ids))
            else "test"
        )
        for index, subject_id in enumerate(subject_ids)
    }
    if any(
        not any(
            row["label"] == label and subject_split[row["subject_id"]] == split
            for row in rows
        )
        for label in LABELS
        for split in ("train", "validation", "test")
    ):
        parser.error(
            "Subject split does not contain both classes in every partition; "
            "add more subjects with varied mask status."
        )

    if output.exists():
        if not args.replace:
            parser.error("Output exists; pass --replace to regenerate it.")
        shutil.rmtree(output)
    output.mkdir(parents=True)

    with (output / "split.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["path", "label", "subject_id", "split"]
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "path": row["path"],
                    "label": row["label"],
                    "subject_id": row["subject_id"],
                    "split": subject_split[row["subject_id"]],
                }
            )

    rng = np.random.default_rng(SEED)
    for index, row in enumerate(rows):
        source = Path(row["path"])
        if not source.is_absolute():
            source = manifest.parent / source
        if not source.is_file():
            parser.error(f"Image not found: {source}")
        try:
            with Image.open(source) as image:
                rgb = np.asarray(image.convert("RGB"))
        except (OSError, ValueError) as exc:
            parser.error(f"Cannot read image {source}: {exc}")
        try:
            box = [float(row[key]) for key in ("x", "y", "w", "h")]
        except ValueError:
            parser.error(f"Invalid face box for {source}")
        if box[2] <= 0 or box[3] <= 0:
            parser.error(f"Face box width and height must be positive: {source}")

        split = subject_split[row["subject_id"]]
        crop_box = crops.jitter(box, rng=rng) if split == "train" else box
        crop = crops.face_crop(rgb, crop_box)
        target = output / split / row["label"] / f"{index:06d}.jpg"
        target.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(crop).convert("RGB").save(target, quality=95)

    print(f"Prepared {len(rows)} face crops in {output}; subjects do not cross splits.")


if __name__ == "__main__":
    main()
