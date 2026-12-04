"""Convert face-box mask annotations into classifier-ready face crops."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import crops

LABEL_TO_CLASS = {
    "with_mask": "mask",
    "without_mask": "no_mask",
    "mask_weared_incorrect": "no_mask",
}


def load_records(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"Expected a JSON array of image records: {path}")
    return payload


def prepare_split(
    annotation_path: Path, image_root: Path, output_root: Path, split: str
) -> tuple[dict[str, int], set[str]]:
    counts = {"mask": 0, "no_mask": 0}
    image_paths: set[str] = set()
    for record_index, record in enumerate(load_records(annotation_path)):
        file_name = record.get("file")
        if not file_name:
            raise ValueError(f"Missing image path in {annotation_path}, record {record_index}")
        image_path = Path(file_name)
        if not image_path.is_absolute():
            image_path = image_root / image_path

        labeled_faces = [
            (face, LABEL_TO_CLASS[face["label"]])
            for face in record.get("faces", [])
            if face.get("label") in LABEL_TO_CLASS
        ]
        if not labeled_faces:
            continue
        if not image_path.is_file():
            raise FileNotFoundError(f"Annotated image not found: {image_path}")
        rgb = crops.load_rgb(image_path)
        image_paths.add(str(Path(file_name)))

        for face, class_name in labeled_faces:
            box = face.get("box")
            if not isinstance(box, list) or len(box) != 4:
                raise ValueError(f"Invalid face box in {annotation_path}, record {record_index}")
            crop = crops.face_crop(rgb, box)
            destination = output_root / split / class_name / f"{counts[class_name]:06d}.jpg"
            destination.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(crop).convert("RGB").save(destination, quality=95)
            counts[class_name] += 1

    if any(count == 0 for count in counts.values()):
        raise ValueError(f"{split} must contain both classes; found {counts}.")
    return counts, image_paths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path, required=True, help="Dataset root containing the annotated image paths.")
    parser.add_argument("--train-json", type=Path, required=True)
    parser.add_argument("--validation-json", type=Path, required=True)
    parser.add_argument("--test-json", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    splits = [
        ("train", args.train_json),
        ("validation", args.validation_json),
    ]
    if args.test_json:
        splits.append(("test", args.test_json))
    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit(f"Output directory is not empty: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)

    seen_images: set[str] = set()
    for split, annotation_path in splits:
        counts, image_paths = prepare_split(
            annotation_path, args.images, args.output, split
        )
        overlap = seen_images.intersection(image_paths)
        if overlap:
            raise ValueError(f"Images occur in multiple splits: {sorted(overlap)[:5]}")
        seen_images.update(image_paths)
        print(f"{split}: {counts}")
    print(f"Crops saved under {args.output}")


if __name__ == "__main__":
    main()
