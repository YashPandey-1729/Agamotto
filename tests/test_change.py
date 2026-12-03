import unittest

import numpy as np

from agamotto.change import change_overlay, compare_road_masks


class RoadChangeTest(unittest.TestCase):
    def test_distinguishes_loss_gain_and_common_roads(self):
        before = np.array([[True, True, False], [False, False, False]])
        after = np.array([[False, True, True], [False, True, True]])
        result = compare_road_masks(before, after)

        np.testing.assert_array_equal(result.lost, [[True, False, False], [False, False, False]])
        np.testing.assert_array_equal(result.gained, [[False, False, True], [False, True, True]])
        np.testing.assert_array_equal(result.unchanged, [[False, True, False], [False, False, False]])
        self.assertEqual(result.lost_fraction, 0.5)

    def test_unchanged_and_empty_before_masks(self):
        roads = np.array([[True, False]])
        self.assertEqual(compare_road_masks(roads, roads).lost_fraction, 0.0)
        self.assertIsNone(compare_road_masks(np.zeros_like(roads), roads).lost_fraction)

    def test_overlay_tints_only_changed_pixels(self):
        photo = np.full((1, 4, 3), 60, np.uint8)
        change = compare_road_masks(np.array([[True, False, True, False]]),
                                    np.array([[False, True, True, False]]))
        overlay = change_overlay(photo, change)
        self.assertGreater(int(overlay[0, 0, 0]), int(overlay[0, 0, 1]))
        self.assertGreater(int(overlay[0, 1, 1]), int(overlay[0, 1, 0]))
        self.assertGreater(int(overlay[0, 1, 2]), int(overlay[0, 1, 0]))
        np.testing.assert_array_equal(overlay[0, 2:], photo[0, 2:])
        self.assertTrue(np.all(photo == 60))

    def test_rejects_misaligned_masks(self):
        with self.assertRaisesRegex(ValueError, "matching image dimensions"):
            compare_road_masks(np.zeros((2, 2), bool), np.zeros((2, 3), bool))
