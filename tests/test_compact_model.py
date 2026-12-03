import unittest
from unittest.mock import patch

try:
    import torch
    from torchvision.models import mobilenet_v3_large
except ImportError as exc:
    raise unittest.SkipTest("Install requirements-train.txt for model tests") from exc

from agamotto.compact_model import COMPACT_ENCODER_WEIGHTS, CompactRoadUNet


class CompactRoadUNetTest(unittest.TestCase):
    def test_pretrained_encoder_request_and_full_resolution_logits(self):
        torch.set_num_threads(min(2, torch.get_num_threads()))
        with patch(
            "agamotto.compact_model.mobilenet_v3_large",
            return_value=mobilenet_v3_large(weights=None),
        ) as factory:
            model = CompactRoadUNet().eval()
        factory.assert_called_once_with(weights=COMPACT_ENCODER_WEIGHTS)

        for height, width in ((512, 512), (65, 67)):
            with self.subTest(height=height, width=width), torch.inference_mode():
                logits = model(torch.rand(1, 3, height, width))
                self.assertEqual(logits.shape, (1, 1, height, width))
                self.assertTrue(torch.isfinite(logits).all())
