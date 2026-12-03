from io import BytesIO
import unittest

import numpy as np
from PIL import Image

from agamotto.data.catalog import TILE_SIZE
from agamotto.demo import (
    decode_reference_mask,
    decode_tile,
    encode_mask_png,
    mask_filename,
    matching_mask_index,
    road_overlay,
    sample_pair,
)


class DemoTest(unittest.TestCase):
    def test_masks_match_tile_stems_and_reject_ambiguous_uploads(self):
        tile_names = ["Tile_A.jpg", "Tile_B.png"]
        mask_names = ["tile_b.png", "tile_a.PNG"]

        self.assertEqual(matching_mask_index("Tile_A.jpg", tile_names, mask_names), 1)
        self.assertEqual(matching_mask_index("Tile_B.png", tile_names, mask_names), 0)
        self.assertIsNone(matching_mask_index("Tile_C.png", ["Tile_C.png"], mask_names))
        self.assertEqual(mask_filename("Tile_A.jpg"), "Tile_A.png")
        with self.assertRaisesRegex(ValueError, "distinct filename stems"):
            matching_mask_index("Tile_A.jpg", ["Tile_A.jpg", "tile_a.png"], mask_names)
        with self.assertRaisesRegex(ValueError, "one reference mask"):
            matching_mask_index("Tile_A.jpg", tile_names, ["tile_a.PNG", "TILE_A.png"])

    def test_sample_overlay_preserves_background_and_download_is_binary_png(self):
        image, mask = sample_pair()
        overlay = road_overlay(image, mask)

        self.assertEqual(image.shape, (TILE_SIZE, TILE_SIZE, 3))
        self.assertEqual(mask.shape, (TILE_SIZE, TILE_SIZE))
        self.assertTrue(0 < mask.mean() < 1)
        np.testing.assert_array_equal(overlay[~mask], image[~mask])
        self.assertTrue(np.any(overlay[mask] != image[mask]))

        encoded = encode_mask_png(mask)
        with Image.open(BytesIO(encoded)) as png:
            self.assertEqual((png.format, png.mode, png.size), ("PNG", "L", (TILE_SIZE, TILE_SIZE)))
            self.assertEqual(set(np.unique(np.asarray(png))), {0, 255})
        np.testing.assert_array_equal(decode_reference_mask(encoded), mask)

    def test_handles_expected_upload_formats_and_rejects_invalid_inputs(self):
        for fmt in ("JPEG", "PNG"):
            with self.subTest(fmt=fmt):
                stream = BytesIO()
                Image.new("RGB", (TILE_SIZE, TILE_SIZE)).save(stream, format=fmt)
                self.assertEqual(decode_tile(stream.getvalue()).shape, (TILE_SIZE, TILE_SIZE, 3))
                with self.assertRaisesRegex(ValueError, "grayscale PNG mask"):
                    decode_reference_mask(stream.getvalue())

        stream = BytesIO()
        Image.new("RGB", (128, 128)).save(stream, format="PNG")
        with self.assertRaisesRegex(ValueError, "512 × 512"):
            decode_tile(stream.getvalue())
        with self.assertRaisesRegex(ValueError, "could not be decoded"):
            decode_tile(b"not an image")
