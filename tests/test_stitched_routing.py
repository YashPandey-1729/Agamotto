from io import BytesIO
from pathlib import Path
import unittest

import numpy as np
from PIL import Image

try:
    import torch
    from agamotto.routing import build_road_graph, find_route
except ModuleNotFoundError as exc:
    if exc.name not in {"torch", "skimage"}:
        raise
    raise unittest.SkipTest("Install requirements-demo.txt for stitched routing tests") from exc

from agamotto.demo import encode_mask_png
from agamotto.inference import RoadPredictor


class StitchedRoutingTest(unittest.TestCase):
    def test_odd_image_exports_a_native_mask_and_routes_across_the_tile_edge(self):
        class RedRoadModel(torch.nn.Module):
            def forward(self, tiles):
                self.assert_tile_shape(tiles)
                return torch.where(tiles[:, :1] > 0, 8.0, -8.0)

            @staticmethod
            def assert_tile_shape(tiles):
                if tiles.shape != (1, 3, 512, 512):
                    raise ValueError("The model must receive a 512 by 512 tile")

        predictor = RoadPredictor(RedRoadModel(), "test", 0.25, 1, Path("test"), torch.device("cpu"))
        image = np.zeros((641, 901, 3), dtype=np.uint8)
        row = 275
        image[row, 20:881, 0] = 255

        with Image.open(BytesIO(encode_mask_png(predictor.predict_image(image)))) as png:
            self.assertEqual((png.size, png.mode, png.format), ((901, 641), "L", "PNG"))
            pixels = np.array(png)
        self.assertEqual(set(np.unique(pixels)), {0, 255})
        np.testing.assert_array_equal(pixels == 255, image[..., 0] == 255)

        start, end = (20, row), (880, row)
        roads = pixels == 255
        route = find_route(build_road_graph(roads), start, end, snap_radius=0)
        seam = route.points.index((511, row))
        self.assertEqual(route.points[seam + 1], (512, row))
        self.assertEqual(route.length, 860)

        water = np.zeros_like(roads)
        water[:, 512] = True
        with self.assertRaisesRegex(ValueError, "No connected route"):
            find_route(build_road_graph(roads, water), start, end, snap_radius=0)
