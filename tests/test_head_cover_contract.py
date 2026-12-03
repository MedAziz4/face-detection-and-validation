import unittest
from io import BytesIO
from PIL import Image
from fastapi.testclient import TestClient
from head_cover.app import app, label_from_score
from head_cover.train import CLASS_NAMES

class LabelContractTests(unittest.TestCase):
    def test_score_above_threshold_means_no_cap(self):
        self.assertEqual(label_from_score(0.8), ("no_cap", 0.8))

    def test_threshold_and_below_mean_cap(self):
        self.assertEqual(label_from_score(0.5), ("cap", 0.5))
        self.assertEqual(label_from_score(0.2), ("cap", 0.8))

    def test_score_must_be_sigmoid_range(self):
        with self.assertRaises(ValueError):
            label_from_score(1.1)

    def test_keras_folder_label_order_is_explicit(self):
        self.assertEqual(CLASS_NAMES, ["cap", "no_cap"])

    def test_upload_contract_in_mock_mode(self):
        image = Image.new("RGB", (32, 32), "white")
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        with TestClient(app) as client:
            health = client.get("/health")
            result = client.post("/predict", files={"file": ("crop.png", buffer.getvalue(), "image/png")})
        self.assertEqual(health.status_code, 200)
        self.assertEqual(result.status_code, 200)
        self.assertEqual(set(result.json()), {"label", "confidence"})
        self.assertIn(result.json()["label"], {"cap", "no_cap"})

if __name__ == "__main__":
    unittest.main()
