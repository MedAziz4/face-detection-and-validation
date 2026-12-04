"""Prepare all Surgical YOLO mask/no-mask annotations with image-level splits."""
from __future__ import annotations

import argparse
import hashlib
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2


CLASS_NAMES = ("mask", "no_mask")
SOURCE_CLASS = {5: "mask", 8: "no_mask"}
SOURCE_SPLITS = ("train", "valid", "test")
OUTPUT_SPLITS = ("train", "validation", "test")
SPLIT_RATIOS = (("train", 0.7), ("validation", 0.15), ("test", 0.15))
SEED = 37


def image_index(images_dir: Path) -> dict[str, list[Path]]:
    index: dict[str, list[Path]] = defaultdict(list)
    for path in images_dir.iterdir():
        if path.is_file():
            index[path.stem].append(path)
    return index


def load_records(dataset: Path) -> list[dict]:
    records = []
    for source_split in SOURCE_SPLITS:
        split_root = dataset / source_split
        labels_dir = split_root / "labels"
        images_dir = split_root / "images"
        if not labels_dir.is_dir() or not images_dir.is_dir():
            raise FileNotFoundError(
                f"Expected images/ and labels/ under {split_root}"
            )
        images = image_index(images_dir)

        for label_path in sorted(labels_dir.glob("*.txt")):
            matches = images.get(label_path.stem, [])
            if len(matches) != 1:
                raise ValueError(
                    f"Expected one matching image for {label_path}, found {len(matches)}"
                )
            image_path = matches[0]
            boxes = []
            for line_number, line in enumerate(
                label_path.read_text(encoding="utf-8").splitlines(), start=1
            ):
                fields = line.split()
                if not fields:
                    continue
                if len(fields) != 5:
                    raise ValueError(
                        f"Invalid YOLO annotation at {label_path}:{line_number}"
                    )
                try:
                    source_class = int(fields[0])
                    coords = tuple(map(float, fields[1:]))
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid YOLO values at {label_path}:{line_number}"
                    ) from exc
                class_name = SOURCE_CLASS.get(source_class)
                if class_name is None:
                    continue
                x_center, y_center, box_width, box_height = coords
                if (
                    not all(0 <= value <= 1 for value in coords)
                    or box_width <= 0
                    or box_height <= 0
                ):
                    raise ValueError(
                        f"Out-of-range target box at {label_path}:{line_number}"
                    )
                boxes.append((class_name, coords))

            if boxes:
                image_hash = hashlib.sha256(image_path.read_bytes()).hexdigest()
                records.append(
                    {
                        "image_path": image_path,
                        "image_hash": image_hash,
                        "boxes": boxes,
                    }
                )
    if not records:
        raise ValueError("No class 5 or class 8 annotations found in the dataset.")
    return records


def split_groups(records: list[dict]) -> dict[str, str]:
    groups: dict[str, list[dict]] = defaultdict(list)
    group_classes: dict[str, set[str]] = defaultdict(set)
    for record in records:
        image_hash = record["image_hash"]
        groups[image_hash].append(record)
        group_classes[image_hash].update(name for name, _ in record["boxes"])

    strata: dict[tuple[str, ...], list[str]] = defaultdict(list)
    for image_hash, classes in group_classes.items():
        strata[tuple(name for name in CLASS_NAMES if name in classes)].append(image_hash)

    rng = random.Random(SEED)
    assignments = {}
    for image_hashes in strata.values():
        rng.shuffle(image_hashes)
        exact = [len(image_hashes) * ratio for _, ratio in SPLIT_RATIOS]
        sizes = [int(value) for value in exact]
        for index in sorted(
            range(len(exact)), key=lambda i: exact[i] - sizes[i], reverse=True
        )[: len(image_hashes) - sum(sizes)]:
            sizes[index] += 1

        cursor = 0
        for (split, _), size in zip(SPLIT_RATIOS, sizes):
            for image_hash in image_hashes[cursor : cursor + size]:
                assignments[image_hash] = split
            cursor += size
    return assignments


def prepare(dataset: Path, output_root: Path) -> None:
    records = load_records(dataset)
    assignments = split_groups(records)

    if output_root.exists():
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True)

    counts = {
        split: Counter({name: 0 for name in CLASS_NAMES})
        for split in OUTPUT_SPLITS
    }
    for record in records:
        split = assignments[record["image_hash"]]
        image = cv2.imread(str(record["image_path"]))
        if image is None:
            raise OSError(f"Could not read image: {record['image_path']}")
        height, width = image.shape[:2]

        for class_name, (x_center, y_center, box_width, box_height) in record["boxes"]:
            x1 = max(0, int((x_center - box_width / 2) * width))
            y1 = max(0, int((y_center - box_height / 2) * height))
            x2 = min(width, int((x_center + box_width / 2) * width))
            y2 = min(height, int((y_center + box_height / 2) * height))
            if x2 <= x1 or y2 <= y1:
                raise ValueError(f"Empty target crop in {record['image_path']}")

            destination = (
                output_root
                / split
                / class_name
                / f"{counts[split][class_name]:05d}.jpg"
            )
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(destination), image[y1:y2, x1:x2]):
                raise OSError(f"Could not write crop: {destination}")
            counts[split][class_name] += 1

    for split in OUTPUT_SPLITS:
        if any(counts[split][name] == 0 for name in CLASS_NAMES):
            raise ValueError(f"{split} must contain both classes; found {counts[split]}")
        print(
            f"{split}: {sum(assignments[group] == split for group in assignments)} "
            f"unique source images, "
            f"{dict(counts[split])} crops"
        )
    print(f"Used {len(assignments)} unique source images across all dataset splits.")
    print(f"Crops saved under {output_root}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.dataset, args.output)


if __name__ == "__main__":
    main()
