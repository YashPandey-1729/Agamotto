from io import BytesIO
from pathlib import Path
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

import numpy as np
from PIL import Image

from agamotto.demo import decode_aerial_image, decode_reference_mask, encode_mask_png
from agamotto.flood import decode_flood_mask


def rgb_image(size: tuple[int, int], image_format: str = "PNG") -> bytes:
    stream = BytesIO()
    Image.new("RGB", size).save(stream, image_format)
    return stream.getvalue()


class NativeSizeDecoderTest(unittest.TestCase):
    def test_native_decoders_preserve_size_and_reject_mismatches(self):
        width, height = 769, 517
        self.assertEqual(decode_aerial_image(rgb_image((width, height))).shape, (height, width, 3))
        mask = np.zeros((height, width), dtype=bool)
        mask[:, 24] = True
        png = encode_mask_png(mask)
        for decode in (decode_reference_mask, decode_flood_mask):
            with self.subTest(decoder=decode.__name__):
                np.testing.assert_array_equal(decode(png, expected_size=(width, height)), mask)
                with self.assertRaisesRegex(ValueError, "512 × 512"):
                    decode(png)

    def test_aerial_upload_checks_side_and_area_limits(self):
        with self.assertRaisesRegex(ValueError, "4,096 pixels per side"):
            decode_aerial_image(rgb_image((4097, 24)))
        with patch("agamotto.demo.MAX_IMAGE_PIXELS", 100):
            with self.assertRaisesRegex(ValueError, "100 pixels total"):
                decode_aerial_image(rgb_image((11, 10)))


class NativeSizeAppTest(unittest.TestCase):
    def test_upload_keeps_native_png_zip_route_flood_and_repair_dimensions(self):
        try:
            import torch
            import streamlit as st
            from streamlit.delta_generator import DeltaGenerator
            from streamlit.testing.v1 import AppTest
        except ImportError as exc:
            self.skipTest(f"Install requirements-demo.txt for the app integration test ({exc})")

        st.cache_resource.clear()
        self.addCleanup(st.cache_resource.clear)
        width, height = 769, 517

        def predict_image_probabilities(image):
            scores = np.full(image.shape[:2], 0.01, dtype=np.float32)
            middle = scores.shape[0] // 2
            scores[middle, :] = 0.9
            scores[middle, 254:260] = 0.22
            return scores

        predictor = Mock(threshold=0.25)
        predictor.predict_image_probabilities.side_effect = predict_image_probabilities
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        with (
            patch("agamotto.inference.load_predictor", return_value=predictor),
            patch("agamotto.route_view.show_route_planner") as route_planner,
            patch.object(
                DeltaGenerator, "download_button", autospec=True, side_effect=DeltaGenerator.download_button,
            ) as download,
            patch("streamlit.download_button", wraps=st.download_button) as zip_download,
        ):
            app = AppTest.from_file(str(app_path), default_timeout=10).run()
            uploads = app.get("file_uploader")
            if not hasattr(uploads[0], "set_value"):
                self.skipTest("This Streamlit version does not support uploads in AppTest")
            uploads[0].set_value([
                ("odd.jpg", rgb_image((width, height), "JPEG"), "image/jpeg"),
                ("tile.png", rgb_image((512, 512)), "image/png"),
            ])
            app.run()
            app.button[0].click().run()
            self.assertFalse(app.exception)
            image, roads, water = route_planner.call_args.args
            self.assertEqual(image.shape, (height, width, 3))
            self.assertEqual(roads.shape, (height, width))
            self.assertIsNone(water)

            outputs = {call.kwargs["file_name"]: call.args[2] for call in download.call_args_list}
            with Image.open(BytesIO(outputs["odd.png"])) as png:
                self.assertEqual((png.size, png.mode), ((width, height), "L"))
                np.testing.assert_array_equal(np.asarray(png), roads.astype(np.uint8) * 255)
            self.assertEqual(zip_download.call_args.kwargs["file_name"], "road_masks.zip")
            with ZipFile(BytesIO(zip_download.call_args.args[1])) as batch:
                self.assertEqual(batch.namelist(), ["odd.png", "tile.png"])
                self.assertEqual(batch.read("odd.png"), outputs["odd.png"])
                with Image.open(BytesIO(batch.read("tile.png"))) as png:
                    self.assertEqual(png.size, (512, 512))

            app.checkbox[0].check().run()
            self.assertFalse(app.exception)
            self.assertIn("1 proposed connection", [caption.value for caption in app.caption])
            self.assertEqual(download.call_args.args[2], outputs["odd.png"])

            route_planner.reset_mock()
            mismatched = encode_mask_png(np.zeros((512, 512), dtype=bool))
            app.get("file_uploader")[1].set_value([("odd_flood.png", mismatched, "image/png")])
            app.run()
            self.assertFalse(app.exception)
            self.assertIn("Expected 769 × 517 pixels", app.error[0].value)
            route_planner.assert_not_called()

            matching = np.zeros((height, width), dtype=bool)
            matching[:, 257] = True
            app.get("file_uploader")[1].set_value([("odd_flood.png", encode_mask_png(matching), "image/png")])
            app.run()
            self.assertFalse(app.exception)
            np.testing.assert_array_equal(route_planner.call_args.args[2], matching)
            self.assertIn("No supported gaps found.", [caption.value for caption in app.caption])

        expected_shapes = [(height, width, 3), (512, 512, 3)]
        calls = predictor.predict_image_probabilities.call_args_list
        self.assertEqual([call.args[0].shape for call in calls], expected_shapes)

    def test_route_thumbnail_maps_browser_clicks_to_the_full_image(self):
        try:
            from agamotto.route_view import _draw_route, _native_point
        except ImportError as exc:
            self.skipTest(f"Install requirements-demo.txt for the route preview test ({exc})")
        preview = _draw_route(np.zeros((800, 1920, 3), dtype=np.uint8), [(1440, 200)], None)
        self.assertEqual(preview.size, (960, 400))
        self.assertEqual(preview.getpixel((720, 95)), (23, 51, 95))
        self.assertEqual(_native_point({"x": 360, "y": 50, "width": 480, "height": 200}, (800, 1920)), (1440, 200))
