import unittest
from importlib.util import find_spec

import numpy as np

if any(find_spec(package) is None for package in ("scipy", "skimage")):
    raise unittest.SkipTest("Install requirements-repair.txt to test gap repair")

from scipy import ndimage

from agamotto.repair import repair_gaps


class GapRepairTest(unittest.TestCase):
    def setUp(self):
        self.roads = np.zeros((48, 48), dtype=bool)
        self.roads[18, 6:17] = True
        self.roads[18, 24:36] = True
        self.probabilities = np.where(self.roads, 0.9, 0.04).astype(np.float32)
        self.probabilities[18, 17:24] = 0.22

    def test_facing_ends_with_probability_support_restore_a_route(self):
        before = self.roads.copy()
        result = repair_gaps(self.roads, self.probabilities)

        self.assertEqual(len(result.bridges), 1)
        bridge = result.bridges[0]
        self.assertEqual((bridge.start, bridge.end), ((18, 16), (18, 24)))
        self.assertEqual(bridge.pixels, tuple((18, column) for column in range(17, 24)))
        self.assertEqual(result.added.dtype, np.bool_)
        self.assertEqual(int(result.added.sum()), 7)
        self.assertEqual(ndimage.label(self.roads | result.added)[1], 1)
        self.assertFalse(np.any(result.added & self.roads))
        np.testing.assert_array_equal(self.roads, before)

    def test_water_on_or_next_to_the_proposed_gap_blocks_it(self):
        for row in (17, 18):
            with self.subTest(row=row):
                water = np.zeros_like(self.roads)
                water[row, 20] = True
                self.assertFalse(repair_gaps(self.roads, self.probabilities, water=water).bridges)

        water = np.zeros_like(self.roads)
        water[16, 20] = True
        self.assertEqual(len(repair_gaps(self.roads, self.probabilities, water=water).bridges), 1)

    def test_each_gap_pixel_and_mean_confidence_are_required(self):
        weak = self.probabilities.copy()
        weak[18, 20] = 0.04
        self.assertFalse(repair_gaps(self.roads, weak).bridges)

        weak[18, 17:24] = 0.14
        self.assertFalse(repair_gaps(self.roads, weak).bridges)

    def test_parallel_offset_and_perpendicular_tangent_are_rejected(self):
        for turn in (False, True):
            with self.subTest(perpendicular=turn):
                roads = self.roads.copy()
                roads[18, 24:36] = False
                if turn:
                    roads[18:30, 24] = True
                else:
                    roads[20, 24:36] = True
                probabilities = np.where(roads, 0.9, 0.22)
                self.assertFalse(repair_gaps(roads, probabilities).bridges)

    def test_nearby_unrelated_component_blocks_bridge(self):
        roads = self.roads.copy()
        roads[17, 20] = True
        self.assertFalse(repair_gaps(roads, self.probabilities).bridges)

    def test_ambiguous_partner_rejects_both_connections(self):
        roads = self.roads.copy()
        roads[18, 24:36] = False
        roads[17, 24:36] = True
        roads[19, 24:36] = True
        for row in (17, 19):
            isolated = roads.copy()
            isolated[row, 24:36] = False
            self.assertEqual(len(repair_gaps(isolated, np.where(isolated, 0.9, 0.22)).bridges), 1)
        self.assertFalse(repair_gaps(roads, np.where(roads, 0.9, 0.22)).bridges)

    def test_crossing_bridges_are_rejected(self):
        roads = np.zeros_like(self.roads)
        roads[24, 5:21] = roads[24, 29:43] = True
        self.assertEqual(len(repair_gaps(roads, np.where(roads, 0.9, 0.22)).bridges), 1)
        roads[5:21, 24] = roads[29:43, 24] = True
        self.assertFalse(repair_gaps(roads, np.where(roads, 0.9, 0.22)).bridges)


if __name__ == "__main__":
    unittest.main()
