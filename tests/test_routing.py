import unittest
from math import sqrt

import numpy as np

try:
    from agamotto.routing import build_road_graph, find_route
except ModuleNotFoundError as exc:
    if exc.name != "skimage":
        raise
    raise unittest.SkipTest("Install requirements-demo.txt for routing tests") from exc


class RoutingTest(unittest.TestCase):
    def test_route_can_turn_at_a_junction(self):
        roads = np.zeros((11, 13), dtype=bool)
        roads[5, 1:12] = True
        roads[1:6, 6] = True
        graph = build_road_graph(roads)
        route = find_route(graph, (1, 4), (6, 1), snap_radius=1)

        self.assertEqual(route.start, (1, 5))
        self.assertEqual(route.end, (6, 1))
        self.assertTrue(all(graph.centerline[y, x] for x, y in route.points))
        self.assertAlmostEqual(route.length, 7 + sqrt(2))

    def test_diagonal_has_euclidean_cost_and_cannot_cross_a_flooded_corner(self):
        roads = np.eye(5, dtype=bool)
        route = find_route(build_road_graph(roads), (0, 0), (4, 4), snap_radius=0)
        self.assertAlmostEqual(route.length, 4 * sqrt(2))

        water = np.zeros_like(roads)
        water[0, 1] = True
        with self.assertRaisesRegex(ValueError, "No connected route"):
            find_route(build_road_graph(roads, water), (0, 0), (4, 4), snap_radius=0)

    def test_flood_switches_to_a_dry_detour_without_mutating_inputs(self):
        roads = np.zeros((9, 11), dtype=bool)
        roads[2, 1:10] = roads[6, 1:10] = True
        roads[2:7, 1] = roads[2:7, 9] = True
        water = np.zeros_like(roads)
        water[2, 5] = True
        original_roads, original_water = roads.copy(), water.copy()
        start, end = (2, 2), (8, 2)

        ordinary = find_route(build_road_graph(roads), start, end, snap_radius=0)
        flooded = build_road_graph(roads, water)
        detour = find_route(flooded, start, end, snap_radius=0)

        self.assertAlmostEqual(ordinary.length, 6)
        self.assertGreater(detour.length, ordinary.length)
        self.assertTrue(any(y == 6 for x, y in detour.points))
        self.assertTrue(all(not water[y, x] for x, y in detour.points))
        np.testing.assert_array_equal(roads, original_roads)
        np.testing.assert_array_equal(water, original_water)
        with self.assertRaisesRegex(ValueError, "start point is flooded"):
            find_route(flooded, (5, 2), end)

    def test_snap_is_bounded_and_does_not_skip_to_a_connected_road(self):
        roads = np.zeros((8, 8), dtype=bool)
        roads[2, 1:7] = roads[4, 1:7] = True
        graph = build_road_graph(roads)

        with self.assertRaisesRegex(ValueError, "No connected route"):
            find_route(graph, (2, 3), (6, 4), snap_radius=1)
        with self.assertRaisesRegex(ValueError, "close to the start point"):
            find_route(graph, (2, 0), (6, 4), snap_radius=1)
        with self.assertRaisesRegex(ValueError, "start point on the image"):
            find_route(graph, (-1, 2), (6, 4))

    def test_flood_can_block_all_roads_or_split_a_sole_route(self):
        roads = np.zeros((5, 7), dtype=bool)
        roads[2, :] = True
        water = np.zeros_like(roads)
        water[:, 3] = True
        with self.assertRaisesRegex(ValueError, "No connected route"):
            find_route(build_road_graph(roads, water), (0, 2), (6, 2), snap_radius=0)
        with self.assertRaisesRegex(ValueError, "No usable roads"):
            find_route(build_road_graph(roads, np.ones_like(roads)), (0, 2), (6, 2))
        with self.assertRaisesRegex(ValueError, "flood mask must match"):
            build_road_graph(roads, water[:1])
