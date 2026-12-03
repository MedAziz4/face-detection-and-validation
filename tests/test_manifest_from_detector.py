import unittest

from tools.build_manifest_from_detector import _select_face_index, _validated_box


class FaceIndexTests(unittest.TestCase):
    def test_selects_only_face_without_explicit_index(self):
        self.assertEqual(_select_face_index("", 1), (0, None))

    def test_requires_index_when_multiple_faces_exist(self):
        index, reason = _select_face_index("", 2)
        self.assertIsNone(index)
        self.assertIn("multiple faces", reason)

    def test_reports_invalid_index_reason(self):
        index, reason = _select_face_index("not-a-number", 1)
        self.assertIsNone(index)
        self.assertEqual(reason, "face_index must be an integer")


class FaceBoxTests(unittest.TestCase):
    def test_validates_and_rounds_box(self):
        result = _validated_box(
            {"box": [10.2, 20.7, 40.1, 50.2]},
            image_size=(100, 100),
        )
        self.assertEqual(result, (10, 21, 40, 50))

    def test_rejects_non_finite_or_out_of_bounds_boxes(self):
        for box in (
            [float("nan"), 0, 10, 10],
            [95, 10, 10, 10],
            [10, 10, 0, 10],
        ):
            with self.subTest(box=box), self.assertRaises(ValueError):
                _validated_box({"box": box}, image_size=(100, 100))


if __name__ == "__main__":
    unittest.main()
