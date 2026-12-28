import unittest

from eval.metrics import ExplicitPromptRelaxedCorrectness, RelaxedCorrectness


class PercentTests(unittest.TestCase):
    def test_explicit_units_cannot_be_rescaled_on_only_one_side(self):
        metric = ExplicitPromptRelaxedCorrectness()
        for prediction, reference in [("50%", "0.5%"), ("0.5%", "50%")]:
            with self.subTest(prediction=prediction):
                self.assertEqual(metric.score(f"Answer: {prediction}", reference), 0.0)

    def test_tolerance_and_mixed_unit_conventions(self):
        metric = RelaxedCorrectness()
        self.assertEqual(metric.score("51%", "50%"), 1.0)
        self.assertEqual(metric.score("54%", "50%"), 0.0)
        self.assertEqual(metric.score("0.5", "50%"), 1.0)
        self.assertEqual(metric.score("50%", "0.5"), 1.0)
        self.assertEqual(metric.score("50", "50%"), 1.0)
