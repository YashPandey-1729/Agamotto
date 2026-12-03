import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

try:
    import torch
except ImportError as exc:
    raise unittest.SkipTest("Install requirements-train.txt for model tests") from exc

from agamotto.data import RoadTileDataset
from agamotto.losses import BCEDiceLoss
from agamotto.metrics import road_scores
from agamotto.model import RoadUNet
from agamotto.overfit import evaluate, save_previews, select_samples


class TrainingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_full_resolution_logits_and_offline_checkpoint_round_trip(self):
        model = RoadUNet(pretrained=False).eval()
        image = torch.randn(1, 3, 512, 512)
        with torch.inference_mode():
            expected = model(image)
        self.assertEqual(tuple(expected.shape), (1, 1, 512, 512))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            torch.save({"model_state_dict": model.state_dict()}, path)
            restored = RoadUNet(pretrained=False).eval()
            restored.load_state_dict(torch.load(path, weights_only=True)["model_state_dict"])
            with torch.inference_mode():
                torch.testing.assert_close(restored(image), expected, rtol=0, atol=0)

    def test_pretrained_encoder_is_requested_explicitly(self):
        from torchvision.models import ResNet18_Weights, resnet18

        with patch("agamotto.model.resnet18", return_value=resnet18(weights=None)) as factory:
            RoadUNet()
        factory.assert_called_once_with(weights=ResNet18_Weights.IMAGENET1K_V1)

    def test_loss_rewards_correct_masks_and_backpropagates_through_both_paths(self):
        criterion = BCEDiceLoss()
        target = torch.zeros(2, 1, 64, 64)
        target[0, :, 10:20, :] = 1
        right = (target * 2 - 1) * 10
        self.assertLess(criterion(right, target).item(), criterion(-right, target).item())
        model = RoadUNet(pretrained=False).train()
        loss = criterion(model(torch.randn(2, 3, 64, 64)), target)
        loss.backward()
        for gradient in (model.stem[0].weight.grad, model.head.weight.grad):
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(gradient.abs().sum().item(), 0)

    def test_large_empty_masks_and_half_logits_have_finite_loss_and_gradients(self):
        logits = torch.zeros(2, 1, 512, 512, dtype=torch.float16, requires_grad=True)
        loss = BCEDiceLoss()(logits, torch.zeros_like(logits))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_road_metrics_with_known_confusion_counts_and_empty_masks(self):
        truth = torch.tensor([[[[1., 1., 0., 0.]]], [[[0., 0., 0., 0.]]]])
        logits = torch.tensor([[[[10., -10., 10., -10.]]], [[[-10., -10., -10., -10.]]]])
        iou, f1 = road_scores(logits, truth)
        torch.testing.assert_close(iou, torch.tensor([1 / 3, 1.]))
        torch.testing.assert_close(f1, torch.tensor([0.5, 1.]))
        missed = road_scores(torch.full_like(truth[:1], -10), truth[:1])
        self.assertEqual(missed[0].item(), 0)
        self.assertEqual(missed[1].item(), 0)
        with self.assertRaises(ValueError):
            road_scores(logits, truth, 1.0)
        with self.assertRaises(ValueError):
            BCEDiceLoss()(logits, truth[:, 0])

    def test_dataset_loader_selection_evaluation_and_native_png_previews(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "images").mkdir()
            (root / "masks").mkdir()
            mask = np.zeros((512, 512), dtype=np.uint8)
            mask[:, 100:120] = 255
            image = np.repeat(mask[..., None], 3, axis=2)
            Image.fromarray(image).save(root / "images/road.png")
            Image.fromarray(mask).save(root / "masks/road.png")
            manifest = {"version": 1, "tiles": [
                {"tile_id": "road", "image": "images/road.png", "mask": "masks/road.png",
                 "split": "train"},
                {"tile_id": "do_not_read", "image": "images/missing.png",
                 "mask": "masks/missing.png", "split": "holdout"},
            ]}
            path = root / "split.json"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            dataset = RoadTileDataset(root, path, "train", augment=False)
            samples = select_samples(dataset, 1, 42)
            self.assertEqual([s["tile_id"] for s in samples], ["road"])
            with self.assertRaises(ValueError):
                select_samples(dataset, 8, 42)

            class PerfectModel(torch.nn.Module):
                def forward(self, image):
                    return torch.where(image[:, :1] > 0, 10., -10.)

            model = PerfectModel()
            loader = torch.utils.data.DataLoader(samples, batch_size=1)
            result = evaluate(model, loader, BCEDiceLoss(), torch.device("cpu"), 0.5)
            self.assertEqual(result["road_iou"], 1.0)
            self.assertEqual(result["road_f1"], 1.0)
            output = root / "previews"
            save_previews(model, dataset, samples, torch.device("cpu"), 0.5, output)
            with Image.open(output / "road_mask.png") as prediction:
                self.assertEqual(prediction.size, (512, 512))
                self.assertEqual(set(np.unique(prediction)), {0, 255})
                np.testing.assert_array_equal(prediction, mask)
            with Image.open(output / "road_comparison.png") as sheet:
                self.assertEqual(sheet.size, (2560, 544))


if __name__ == "__main__":
    unittest.main()
