import unittest
from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

from mask.app import app, label_from_score
from mask.train import CLASS_NAMES
from tools.prepare_mask_crops import LABEL_TO_CLASS


class MaskContractTests(unittest.TestCase):
    def test_score_above_threshold_means_no_mask(self):
        self.assertEqual(label_from_score(0.8), ("no_mask", 0.8))

    def test_threshold_and_below_mean_mask(self):
        self.assertEqual(label_from_score(0.5), ("mask", 0.5))
        self.assertEqual(label_from_score(0.2), ("mask", 0.8))

    def test_score_must_be_sigmoid_range(self):
        with self.assertRaises(ValueError):
            label_from_score(1.1)

    def test_training_label_order_is_explicit(self):
        self.assertEqual(CLASS_NAMES, ["mask", "no_mask"])

    def test_incorrectly_worn_mask_maps_to_no_mask(self):
        self.assertEqual(LABEL_TO_CLASS["mask_weared_incorrect"], "no_mask")
        self.assertEqual(LABEL_TO_CLASS["without_mask"], "no_mask")

    def test_upload_contract_in_mock_mode(self):
        image = Image.new("RGB", (32, 32), "white")
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        with TestClient(app) as client:
            health = client.get("/health")
            result = client.post(
                "/predict",
                files={"file": ("face.png", buffer.getvalue(), "image/png")},
            )
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json()["mode"], "mock")
        self.assertEqual(result.status_code, 200)
        self.assertEqual(set(result.json()), {"label", "confidence"})
        self.assertIn(result.json()["label"], {"mask", "no_mask"})

    def test_invalid_upload_is_rejected(self):
        with TestClient(app) as client:
            result = client.post(
                "/predict", files={"file": ("invalid.png", b"not an image", "image/png")}
            )
        self.assertEqual(result.status_code, 400)
        self.assertEqual(result.json()["detail"], "invalid_image")


if __name__ == "__main__":
    unittest.main()
