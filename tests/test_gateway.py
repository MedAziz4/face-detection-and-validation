import unittest

from gateway.decisions import decide_verdict


class GatewayDecisionTests(unittest.TestCase):
    def test_compliant_known_person(self):
        verdict, reasons = decide_verdict(
            {"name": "staff_01", "similarity": 0.9},
            {"label": "mask", "confidence": 0.95},
            {"label": "cap", "confidence": 0.91},
        )
        self.assertEqual(verdict, "compliant")
        self.assertEqual(reasons, [])

    def test_unknown_identity_remains_alert_when_classifiers_succeed(self):
        verdict, reasons = decide_verdict(
            {"name": "unknown", "similarity": 0.3},
            {"label": "mask", "confidence": 0.95},
            {"label": "cap", "confidence": 0.91},
        )
        self.assertEqual(verdict, "alert")
        self.assertEqual(reasons, ["unknown_identity"])

    def test_missing_equipment_is_non_compliant(self):
        verdict, reasons = decide_verdict(
            {"name": "staff_01", "similarity": 0.9},
            {"label": "no_mask", "confidence": 0.95},
            {"label": "no_cap", "confidence": 0.91},
        )
        self.assertEqual(verdict, "non_compliant")
        self.assertEqual(reasons, ["no_mask", "no_cap"])

    def test_unavailable_or_low_confidence_service_requires_manual_check(self):
        verdict, reasons = decide_verdict(
            {"name": "staff_01", "similarity": 0.9},
            {"label": "mask", "confidence": 0.55},
            None,
        )
        self.assertEqual(verdict, "manual_check")
        self.assertEqual(reasons, ["low_mask_confidence", "head_cover_unavailable"])

    def test_uncertainty_takes_precedence_over_unknown_identity(self):
        verdict, reasons = decide_verdict(
            {"name": "unknown", "similarity": 0.3},
            None,
            {"label": "cap", "confidence": 0.9},
        )
        self.assertEqual(verdict, "manual_check")
        self.assertEqual(reasons, ["unknown_identity", "mask_unavailable"])


if __name__ == "__main__":
    unittest.main()
