import os
import unittest
from io import BytesIO
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

os.environ.setdefault("MASK_MODE", "mock")

from mask.app import app, label_from_score


class MaskContractTests(unittest.TestCase):
    def test_score_maps_to_expected_label_and_confidence(self):
        self.assertEqual(label_from_score(0.8), ("no_mask", 0.8))
        self.assertEqual(label_from_score(0.2), ("mask", 0.8))

    def test_threshold_is_inclusive_for_mask(self):
        self.assertEqual(label_from_score(0.5), ("mask", 0.5))

    def test_score_must_be_finite_and_in_sigmoid_range(self):
        for invalid in (-0.1, 1.1, float("nan"), float("inf")):
            with self.subTest(score=invalid), self.assertRaises(ValueError):
                label_from_score(invalid)

    def test_mock_upload_contract_and_health(self):
        image = Image.new("RGB", (32, 32), "white")
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        with patch("mask.app.MODE", "mock"), TestClient(app) as client:
            health = client.get("/health")
            result = client.post(
                "/predict",
                files={"file": ("face.png", buffer.getvalue(), "image/png")},
            )
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json()["mode"], "mock")
        self.assertEqual(health.json()["input"], "face_crop")
        self.assertEqual(result.status_code, 200)
        self.assertEqual(set(result.json()), {"label", "confidence"})
        self.assertIn(result.json()["label"], {"mask", "no_mask"})

    def test_invalid_upload_returns_400(self):
        with patch("mask.app.MODE", "mock"), TestClient(app) as client:
            result = client.post(
                "/predict",
                files={"file": ("not-image.png", b"not an image", "image/png")},
            )
        self.assertEqual(result.status_code, 400)
        self.assertEqual(result.json()["detail"], "invalid_image")


if __name__ == "__main__":
    unittest.main()
