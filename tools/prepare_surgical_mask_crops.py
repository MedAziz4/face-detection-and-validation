"""Prepare Surgical Dataset YOLO facial boxes as mask/no-mask crops."""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2


CLASS_NAMES = ("mask", "no_mask")
SOURCE_CLASS = {5: "mask", 8: "no_mask"}
SPLIT_NAMES = {"train": "train", "valid": "validation", "test": "test"}


def find_image(images_dir: Path, label_stem: str) -> Path:
    matches = [path for path in images_dir.iterdir() if path.is_file() and path.stem == label_stem]
    if not matches:
        raise FileNotFoundError(f"Image not found for {label_stem}")
    if len(matches) > 1:
        raise ValueError(f"Multiple images found for {label_stem}: {matches}")
    return matches[0]


def crop_for_split(dataset: Path, split: str, output_root: Path) -> dict[str, int]:
    source_split = "valid" if split == "validation" else split
    labels_dir = dataset / source_split / "labels"
    images_dir = dataset / source_split / "images"
    counts = {name: 0 for name in CLASS_NAMES}
    stems_seen: set[str] = set()

    for label_path in sorted(labels_dir.glob("*.txt")):
        image_path = find_image(images_dir, label_path.stem)
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")
        height, width = image.shape[:2]
        class_names = set()

        for line in label_path.read_text(encoding="utf-8").splitlines():
            fields = line.strip().split()
            if len(fields) != 5:
                continue
            source_class = int(fields[0])
            class_name = SOURCE_CLASS.get(source_class)
            if class_name is None:
                continue

            _, x_center, y_center, box_width, box_height = map(float, fields)
            x1 = max(0, int((x_center - box_width / 2) * width))
            y1 = max(0, int((y_center - box_height / 2) * height))
            x2 = min(width, int((x_center + box_width / 2) * width))
            y2 = min(height, int((y_center + box_height / 2) * height))
            if x2 <= x1 or y2 <= y1:
                continue

            crop = image[y1:y2, x1:x2]
            output = (
                output_root
                / split
                / class_name
                / f"{counts[class_name]:05d}.jpg"
            )
            output.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(output), crop)
            counts[class_name] += 1
            class_names.add(class_name)

        if class_names:
            stems_seen.add(label_path.stem)

    if any(count == 0 for count in counts.values()):
        raise ValueError(f"{split} must contain both classes; found {counts}")
    return counts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.output.exists():
        shutil.rmtree(args.output)
    args.output.mkdir(parents=True)

    for split in SPLIT_NAMES.values():
        counts = crop_for_split(args.dataset, split, args.output)
        print(f"{split}: {counts}")
    print(f"Crops saved under {args.output}")


if __name__ == "__main__":
    main()
