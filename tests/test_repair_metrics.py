import unittest

import numpy as np

try:
    from agamotto.evaluate_repair import FALSE_CONNECTION, RESTORED, UNVERIFIED, score_connections
    from agamotto.repair import Bridge
except ModuleNotFoundError as exc:
    if exc.name not in {"scipy", "skimage", "torch"}:
        raise
    raise unittest.SkipTest("Install the repair and training dependencies for connection metrics") from exc


class RepairConnectionMetricTest(unittest.TestCase):
    def setUp(self):
        self.original = np.zeros((21, 30), dtype=bool)
        self.original[10, 3:9] = True
        self.original[10, 15:23] = True
        self.added = np.zeros_like(self.original)
        self.added[10, 9:15] = True
        self.bridge = Bridge((10, 8), (10, 15), tuple((10, col) for col in range(9, 15)), 0.2)

    def score(self, truth):
        return score_connections(self.original, self.added, truth, (self.bridge,))[0]

    def test_continuous_local_label_confirms_restored_route(self):
        score = self.score(self.original | self.added)
        self.assertEqual(score["status"], RESTORED)
        self.assertTrue(score["joins_distinct_predicted_components"])
        self.assertEqual(score["labeled_pixel_support"], 1.0)

    def test_long_labeled_detour_is_not_support_for_shortcut(self):
        truth = self.original.copy()
        truth[4:11, [8, 15]] = True
        truth[4, 8:16] = True
        score = self.score(truth)
        self.assertEqual(score["status"], FALSE_CONNECTION)
        self.assertTrue(score["joins_distinct_predicted_components"])

    def test_unlabeled_endpoint_is_unverified(self):
        truth = self.original.copy()
        truth[:, 15:] = False
        score = self.score(truth)
        self.assertEqual(score["status"], UNVERIFIED)
        self.assertEqual(score["reason"], "endpoint_label_support_missing_or_ambiguous")


if __name__ == "__main__":
    unittest.main()
