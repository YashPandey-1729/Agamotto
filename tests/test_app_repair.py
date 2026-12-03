import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

try:
    import streamlit as st
    import torch
    from streamlit.delta_generator import DeltaGenerator
    from streamlit.testing.v1 import AppTest
except ImportError as exc:
    raise unittest.SkipTest("Install requirements-demo.txt for Streamlit tests") from exc

from agamotto.demo import encode_mask_png


class GapRepairAppTest(unittest.TestCase):
    def test_flood_updates_repair_preview_without_changing_original_download(self):
        st.cache_resource.clear()
        self.addCleanup(st.cache_resource.clear)
        scores = np.full((512, 512), 0.01, dtype=np.float32)
        scores[64, 32:64] = 0.9
        scores[64, 64:70] = 0.22
        scores[64, 70:105] = 0.9
        original_png = encode_mask_png(scores >= 0.25)
        predictor = Mock(threshold=0.25)
        predictor.predict_image_probabilities.return_value = scores

        tile = BytesIO()
        Image.new("RGB", (512, 512)).save(tile, "PNG")
        water = np.zeros((512, 512), dtype=bool)
        water[:, 66] = True
        incorrect_size = encode_mask_png(water[:100])

        app_path = Path(__file__).resolve().parents[1] / "app.py"
        with (
            patch("agamotto.inference.load_predictor", return_value=predictor),
            patch.object(
                DeltaGenerator, "download_button", autospec=True, side_effect=DeltaGenerator.download_button,
            ) as download,
        ):
            app = AppTest.from_file(str(app_path)).run()
            uploads = app.get("file_uploader")
            if not hasattr(uploads[0], "set_value"):
                self.skipTest("This Streamlit version does not support uploads in AppTest")
            uploads[0].set_value([("roads.png", tile.getvalue(), "image/png")])
            app.run()
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertFalse(app.checkbox[0].value)

            app.checkbox[0].check().run()
            self.assertFalse(app.exception)
            self.assertIn("1 proposed connection", [caption.value for caption in app.caption])

            app.get("file_uploader")[1].set_value([("roads_flood.png", encode_mask_png(water), "image/png")])
            app.run()
            self.assertFalse(app.exception)
            self.assertIn("No supported gaps found.", [caption.value for caption in app.caption])

            app.get("file_uploader")[1].set_value([("roads_flood.png", incorrect_size, "image/png")])
            app.run()
            self.assertFalse(app.exception)
            self.assertTrue(app.info)
            self.assertIn("valid matching flood mask", app.info[0].value)

        predictor.predict_image_probabilities.assert_called_once()
        exported = [call.args[2] for call in download.call_args_list if call.kwargs.get("file_name") == "roads.png"]
        self.assertGreaterEqual(len(exported), 4)
        self.assertTrue(all(payload == original_png for payload in exported))
