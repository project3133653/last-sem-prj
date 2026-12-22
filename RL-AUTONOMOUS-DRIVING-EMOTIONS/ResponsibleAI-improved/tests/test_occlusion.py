import unittest
from types import SimpleNamespace as Obj

import numpy as np

from carla_env.occlusion import projected_box, visibility, visible_actors
from carla_env.dash_metrics import DashMetrics


class OcclusionTests(unittest.TestCase):
    def actor(self, actor_id, x, kind="walker.pedestrian.0001"):
        vertices = [Obj(x=x, y=y, z=z) for y in (-1, 1) for z in (-1, 1)]
        return Obj(id=actor_id, type_id=kind, get_transform=lambda: None,
                   bounding_box=Obj(get_world_vertices=lambda pose: vertices),
                   get_location=lambda: Obj(x=x, y=0, z=0))

    def test_van_masks_roadside_and_conflict_observations(self):
        walker = self.actor(11, 6)
        van = self.actor(12, 4, "vehicle.mercedes.sprinter")
        image = np.zeros((80, 160, 3), np.uint8)
        image[35:45, 75:85] = [15, 55, 13]
        image[0, 0] = [12, 31, 77]  # outside the walker projection
        counts = visibility(image, np.eye(4), [van, walker])
        self.assertEqual(counts, {11: 0, 12: 100})
        self.assertEqual(visible_actors([van, walker], counts), [van])
        image[40, 80] = [12, 42, 61]
        counts = visibility(image, np.eye(4), [van, walker])
        self.assertEqual(counts[walker.id], 1)
        self.assertEqual(visible_actors([van, walker], counts), [van, walker])

    def test_one_instance_not_counted_for_two_people(self):
        image = np.zeros((80, 160, 3), np.uint8)
        image[40, 80] = [12, 30, 60]
        actors = [self.actor(1, 10), self.actor(2, 4)]
        self.assertEqual(visibility(image, np.eye(4), actors), {1: 0, 2: 1})

    def test_behind_camera(self):
        corners = [Obj(x=-5, y=0, z=1)]
        self.assertIsNone(projected_box(corners, np.eye(4), 160, 80))

    def test_hidden_duration_resets_when_visible(self):
        site = Obj(walker=Obj(id=1), van=Obj(id=2), side="right", trigger_tick=None)
        metrics = DashMetrics(site)
        for step, n in enumerate((0, 0, 3, 0), 1):
            metrics.update(None, {"step": step}, {1: n, 2: 100})
        self.assertEqual(metrics.hidden_ticks, 1)
        self.assertEqual(metrics.result()["first_visible_tick"], 3)
        self.assertEqual(DashMetrics(site).hidden_ticks, 0)
