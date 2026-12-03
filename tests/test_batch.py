from io import BytesIO
import unittest
from zipfile import ZipFile

import numpy as np
from PIL import Image

from agamotto.batch import export_folder_results, folder_output_names, folder_paths, match_folder_masks
from agamotto.demo import encode_mask_png


class FolderBatchTest(unittest.TestCase):
    def test_matches_by_relative_path_and_filename(self):
        images = folder_paths([
            "flood/test_001.png", "flood/test_002.png",
            "flood/north/a.png", "flood/south/a.png", "flood/south/a.jpg",
        ])
        masks = folder_paths([
            "mask/south/a.png", "mask/test_002.png", "mask/west/a.png", "mask/TEST_001.PNG",
        ])

        self.assertEqual(
            match_folder_masks(images, masks),
            ({1: 1, 3: 0}, ["west/a.png", "TEST_001.PNG"]),
        )
        self.assertEqual(folder_output_names(images)[2:4], ["north/a.png", "south/a.png"])
        with self.assertRaisesRegex(ValueError, "same relative path"):
            match_folder_masks(images, ["test_002.png", "test_002.png"])

    def test_output_names_avoid_same_stems_and_subfolder_collisions(self):
        self.assertEqual(
            folder_output_names(["tile.jpg", "tile.png", "other.jpeg", "other.png/nested.png"]),
            ["tile (2).png", "tile.png", "other (2).png", "other.png/nested.png"],
        )

    def test_folder_paths_normalize_separators_and_reject_unsafe_names(self):
        self.assertEqual(folder_paths([r"flood\nested\tile.png"]), ["nested/tile.png"])
        for name in (
            "", "/flood/tile.png", "C:/flood/tile.png", r"\\host\flood\tile.png",
            "flood/../tile.png", "flood/./tile.png", "flood//tile.png",
            "flood/folder:stream/tile.png", "flood/tile\x00.png",
        ):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "Invalid folder upload path"):
                folder_paths([name])

    def test_zip_exports_binary_masks_and_color_overlays_for_all_valid_images(self):
        image = BytesIO()
        Image.new("RGB", (3, 1), (80, 80, 80)).save(image, format="PNG")
        roads = encode_mask_png(np.array([[True, True, False]]))
        water = BytesIO(encode_mask_png(np.array([[False, True, True]])))
        names = folder_paths(["flood/north/tile.png", "flood/south/tile.png"])
        matches, _ = match_folder_masks(names, folder_paths(["mask/south/tile.png"]))

        archive, errors = export_folder_results(
            [image, image], [water], folder_output_names(names), {0: roads, 1: roads}, matches,
        )

        self.assertEqual(errors, {})
        with ZipFile(BytesIO(archive)) as results:
            self.assertCountEqual(results.namelist(), [
                "road_masks/north/tile.png", "road_masks/south/tile.png",
                "overlays/north/tile.png", "overlays/south/tile.png",
            ])
            for name in names:
                self.assertEqual(results.read(f"road_masks/{name}"), roads)
            with Image.open(BytesIO(results.read("overlays/north/tile.png"))) as dry:
                np.testing.assert_array_equal(dry, [[(57, 155, 150), (57, 155, 150), (80, 80, 80)]])
            with Image.open(BytesIO(results.read("overlays/south/tile.png"))) as flooded:
                np.testing.assert_array_equal(flooded, [[(20, 192, 72), (211, 46, 53), (80, 80, 80)]])

    def test_invalid_matched_mask_is_reported_without_a_dry_overlay(self):
        image = BytesIO()
        Image.new("RGB", (2, 1)).save(image, format="PNG")
        roads = encode_mask_png(np.ones((1, 2), dtype=bool))
        wrong_size = BytesIO(encode_mask_png(np.ones((2, 2), dtype=bool)))

        archive, errors = export_folder_results(
            [image, image], [wrong_size], ["bad.png", "dry.png"], {0: roads, 1: roads}, {0: 0},
        )

        self.assertEqual(set(errors), {0})
        self.assertIn("2 × 1", errors[0])
        with ZipFile(BytesIO(archive)) as results:
            self.assertCountEqual(results.namelist(), [
                "road_masks/bad.png", "road_masks/dry.png", "overlays/dry.png",
            ])

    def test_jpeg_images_can_use_same_filename_jpeg_masks(self):
        image, water = BytesIO(), BytesIO()
        Image.new("RGB", (2, 1), (80, 80, 80)).save(image, format="JPEG")
        Image.new("L", (2, 1), 255).save(water, format="JPEG")
        roads = encode_mask_png(np.ones((1, 2), dtype=bool))
        names = folder_paths(["flood/tile.jpg"])
        matches, _ = match_folder_masks(names, folder_paths(["mask/tile.jpg"]))

        archive, errors = export_folder_results([image], [water], folder_output_names(names), {0: roads}, matches)

        self.assertEqual(errors, {})
        with ZipFile(BytesIO(archive)) as results, Image.open(BytesIO(results.read("overlays/tile.png"))) as overlay:
            self.assertEqual(overlay.getpixel((0, 0)), (211, 46, 53))
