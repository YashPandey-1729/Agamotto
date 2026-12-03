import unittest
from io import BytesIO

import numpy as np
from PIL import Image

from agamotto.flood import decode_flood_mask, flood_overlay, match_flood_masks


class FloodTest(unittest.TestCase):
    def test_decodes_grayscale_and_rgb_pngs_and_rejects_wrong_dimensions(self):
        pixels = np.zeros((512, 512), dtype=np.uint8)
        pixels[:8] = 255
        for array in (pixels, np.repeat(pixels[..., None], 3, axis=2)):
            with self.subTest(shape=array.shape):
                content = BytesIO()
                Image.fromarray(array).save(content, "PNG")
                water = decode_flood_mask(content.getvalue())
                self.assertEqual(water.dtype, np.bool_)
                np.testing.assert_array_equal(water, pixels == 255)

        content = BytesIO()
        Image.fromarray(pixels[:20]).save(content, "PNG")
        with self.assertRaisesRegex(ValueError, "512"):
            decode_flood_mask(content.getvalue())

    def test_palette_and_alpha_use_visible_pixel_colors(self):
        indices = np.zeros((512, 512), dtype=np.uint8)
        indices[0, :3] = (0, 1, 2)
        palette = Image.frombytes("P", (512, 512), indices.tobytes())
        palette.putpalette([0, 0, 0, 255, 255, 255, 255, 255, 255] + [0] * 759)
        palette.info["transparency"] = 2
        for mask in (palette, palette.convert("LA"), palette.convert("RGBA")):
            with self.subTest(mode=mask.mode):
                content = BytesIO()
                mask.save(content, "PNG")
                water = decode_flood_mask(content.getvalue())
                self.assertEqual(water[0, :3].tolist(), [False, True, False])
                self.assertEqual(np.count_nonzero(water), 1)

    def test_overlay_uses_fraction_of_roads_and_leaves_background_intact(self):
        image = np.full((2, 3, 3), 80, dtype=np.uint8)
        roads = np.array([[True, True, False], [False, False, False]])
        water = np.array([[False, True, True], [False, True, False]])
        overlay, fraction = flood_overlay(image, roads, water)

        self.assertEqual(fraction, 0.5)
        np.testing.assert_array_equal(overlay[~roads], image[~roads])
        self.assertEqual(int(overlay[0, 0].argmax()), 1)  # green
        self.assertEqual(int(overlay[0, 1].argmax()), 0)  # red
        self.assertEqual(flood_overlay(image, roads, np.ones_like(water))[1], 0.0)
        self.assertEqual(flood_overlay(image, roads, np.zeros_like(water))[1], 1.0)
        overlay, fraction = flood_overlay(image, np.zeros_like(roads), water)
        self.assertIsNone(fraction)
        np.testing.assert_array_equal(overlay, image)

    def test_matching_is_case_insensitive_and_single_pairs_allow_any_mask_name(self):
        self.assertEqual(match_flood_masks(["one.jpg"], ["water.png"]), ({0: 0}, []))
        pairs, warnings = match_flood_masks(
            ["sample_1.jpg", "sample_2.png", "sample_3.jpg"],
            ["SAMPLE_2_FLOOD.PNG", "sample_1.png", "other.png"],
        )
        self.assertEqual(pairs, {0: 1, 1: 0})
        self.assertEqual(len(warnings), 1)
        self.assertIn("other.png", warnings[0])

    def test_matching_rejects_duplicate_masks_and_ambiguous_tile_names(self):
        pairs, warnings = match_flood_masks(
            ["one.jpg", "two.png", "two_flood.jpg", "three.jpg"],
            ["one.png", "one_flood.png", "two_flood.png", "three_flood.png"],
        )
        self.assertEqual(pairs, {3: 3})
        self.assertTrue(any("multiple flood masks" in message for message in warnings))
        self.assertTrue(any("multiple tiles" in message for message in warnings))
