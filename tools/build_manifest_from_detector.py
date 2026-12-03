"""Add face boxes returned by the detector service to a dataset manifest."""
from __future__ import annotations

import argparse
import csv
import math
import os
from pathlib import Path
from typing import Any

import requests

INPUT_FIELDS = {"path", "label", "subject_id"}
MANIFEST_FIELDS = ["path", "label", "subject_id", "x", "y", "w", "h"]
UNRESOLVED_FIELDS = ["path", "reason", "faces_found"]
DETECTOR_TIMEOUT_SECONDS = 120


def _read_detection(image_path: Path, url: str) -> tuple[list[Any], tuple[int, int]]:
    try:
        with image_path.open("rb") as image_file:
            response = requests.post(
                url,
                files={"file": (image_path.name, image_file)},
                timeout=DETECTOR_TIMEOUT_SECONDS,
            )
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException as exc:
        raise ValueError(f"detector request failed: {exc}") from exc
    except ValueError as exc:
        raise ValueError("detector returned invalid JSON") from exc

    if not isinstance(payload, dict):
        raise ValueError("detector response must be a JSON object")
    faces = payload.get("faces")
    image_size = payload.get("image_size")
    if not isinstance(faces, list):
        raise ValueError("detector response has no valid faces list")
    if not isinstance(image_size, (list, tuple)) or len(image_size) != 2:
        raise ValueError("detector response has no valid image_size")

    try:
        width, height = (float(value) for value in image_size)
    except (TypeError, ValueError) as exc:
        raise ValueError("detector image_size must contain numeric dimensions") from exc
    if (
        not math.isfinite(width)
        or not math.isfinite(height)
        or width <= 0
        or height <= 0
        or not width.is_integer()
        or not height.is_integer()
    ):
        raise ValueError("detector image_size must contain positive integer dimensions")
    return faces, (int(width), int(height))


def _select_face_index(requested: str, face_count: int) -> tuple[int | None, str | None]:
    if face_count == 0:
        return None, "no face detected"
    if not requested:
        if face_count == 1:
            return 0, None
        return None, "multiple faces: verify the image and set face_index"
    try:
        index = int(requested)
    except ValueError:
        return None, "face_index must be an integer"
    if index < 0 or index >= face_count:
        return None, f"face_index {index} is out of range for {face_count} detected face(s)"
    return index, None


def _validated_box(face: Any, image_size: tuple[int, int]) -> tuple[int, int, int, int]:
    if not isinstance(face, dict):
        raise ValueError("detector face entry must be an object")
    box = face.get("box")
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        raise ValueError("detector face has no valid [x, y, w, h] box")
    try:
        x, y, width, height = (float(value) for value in box)
    except (TypeError, ValueError) as exc:
        raise ValueError("face box must contain numeric coordinates") from exc

    image_width, image_height = image_size
    if (
        not all(math.isfinite(value) for value in (x, y, width, height))
        or x < 0
        or y < 0
        or width <= 0
        or height <= 0
        or x + width > image_width
        or y + height > image_height
    ):
        raise ValueError("face box is non-finite, non-positive, or outside the image")

    result = tuple(int(round(value)) for value in (x, y, width, height))
    if result[2] <= 0 or result[3] <= 0:
        raise ValueError("face box is too small after conversion to pixel coordinates")
    return result


def _write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="CSV: path,label,subject_id[,face_index]")
    parser.add_argument("--output", type=Path, required=True, help="CSV manifest with face boxes")
    parser.add_argument("--url", default="http://127.0.0.1:8001/detect", help="Detector service URL")
    parser.add_argument("--unresolved", type=Path, help="CSV for images without an unambiguous face box")
    parser.add_argument(
        "--labels",
        nargs="+",
        default=["cap", "no_cap"],
        help="Allowed labels (default: cap no_cap; use mask no_mask for mask data)",
    )
    args = parser.parse_args()

    input_path = args.input.resolve()
    output_path = args.output.resolve()
    unresolved_path = (args.unresolved or args.output.with_name("unresolved_faces.csv")).resolve()
    if len({input_path, output_path, unresolved_path}) != 3:
        parser.error("Input, manifest output, and unresolved report must be different files.")
    if not input_path.is_file():
        parser.error(f"Input CSV not found: {input_path}")

    allowed_labels = {label.strip() for label in args.labels if label.strip()}
    if not allowed_labels:
        parser.error("Provide at least one non-empty label.")

    with input_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not INPUT_FIELDS.issubset(reader.fieldnames):
            parser.error("Input CSV must contain path,label,subject_id and may contain face_index.")
        rows = list(reader)
    if not rows:
        parser.error("Input CSV contains no data rows.")

    manifest_rows: list[dict[str, Any]] = []
    unresolved_rows: list[dict[str, Any]] = []
    for row in rows:
        original_path = (row.get("path") or "").strip()
        label = (row.get("label") or "").strip()
        subject_id = (row.get("subject_id") or "").strip()
        if not original_path or label not in allowed_labels or not subject_id:
            unresolved_rows.append({
                "path": original_path,
                "reason": f"non-empty path/subject_id and label in {sorted(allowed_labels)} are required",
                "faces_found": "",
            })
            continue

        image_path = Path(original_path)
        if not image_path.is_absolute():
            image_path = input_path.parent / image_path
        if not image_path.is_file():
            unresolved_rows.append({
                "path": original_path,
                "reason": f"image not found: {image_path}",
                "faces_found": "",
            })
            continue

        try:
            faces, image_size = _read_detection(image_path, args.url)
        except ValueError as exc:
            unresolved_rows.append({
                "path": original_path,
                "reason": str(exc),
                "faces_found": "",
            })
            continue

        index, selection_error = _select_face_index(
            (row.get("face_index") or "").strip(), len(faces)
        )
        if selection_error:
            unresolved_rows.append({
                "path": original_path,
                "reason": selection_error,
                "faces_found": len(faces),
            })
            continue

        try:
            x, y, width, height = _validated_box(faces[index], image_size)
        except (IndexError, ValueError) as exc:
            unresolved_rows.append({
                "path": original_path,
                "reason": str(exc),
                "faces_found": len(faces),
            })
            continue

        try:
            manifest_path = os.path.relpath(image_path, output_path.parent)
        except ValueError:
            manifest_path = str(image_path)
        manifest_rows.append({
            "path": manifest_path,
            "label": label,
            "subject_id": subject_id,
            "x": x,
            "y": y,
            "w": width,
            "h": height,
        })

    _write_csv(output_path, MANIFEST_FIELDS, manifest_rows)
    _write_csv(unresolved_path, UNRESOLVED_FIELDS, unresolved_rows)
    print(f"Manifest created: {output_path} ({len(manifest_rows)} images)")
    print(f"Needs review: {unresolved_path} ({len(unresolved_rows)} images)")


if __name__ == "__main__":
    main()
