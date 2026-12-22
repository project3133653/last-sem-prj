import unittest
from types import SimpleNamespace as Obj

from carla_env.driving import Traffic, Encounters, command
from carla_env.rewards import Reward, base_reward
from carla_env.state_commons import Route


def point(x, y=0):
    return Obj(x=x, y=y)


class DrivingTests(unittest.TestCase):
    def test_control_replay_without_light(self):
        replay = [command(a, 6, Traffic()) for a in [2, 1, 0, 2]]
        self.assertEqual([x[0] for x in replay], [25, 12, 0, 25])
        self.assertGreater(replay[0][1], 0)
        self.assertGreater(replay[1][2], 0)
        self.assertEqual(replay[2][2], 1)
        self.assertEqual(replay[0], replay[3])

    def test_gap_and_validity(self):
        route = Route([Obj(transform=Obj(location=point(i))) for i in range(50)])
        box = Obj(extent=point(2))
        ego = Obj(bounding_box=box, get_velocity=lambda: point(7))

        def vehicle(x, y, speed, heading=1):
            transform = Obj(location=point(x, y), get_forward_vector=lambda: point(heading))
            return Obj(id=x, type_id="vehicle.car", is_alive=True, bounding_box=box,
                       get_transform=lambda: transform, get_velocity=lambda: point(speed))

        for speed in [2, 7, 8]:
            traffic = route.traffic(ego, 0, 0, [vehicle(5, 3.5, 0), vehicle(7, 0, 0, -1),
                                               vehicle(10, 0, speed)], [])
            self.assertEqual(traffic.gap_m, 6)
            self.assertEqual(traffic.ttc_s, 1.2 if speed == 2 else None)
            self.assertEqual(command(2, 7, traffic, True)[3], speed == 2)
            self.assertEqual(command(2, 7, traffic)[0], 25)
            self.assertEqual(traffic.features()[-2:], [0, 0])

    def test_encounter_counts(self):
        for collision in [0, 8]:
            events = Encounters()
            for _ in range(20):
                events.update(Traffic(8, 6, 5, 20, 10))
            events.update(Traffic(), collision, True)
            self.assertEqual((events.leads, events.pedestrians), (1, 1))
            self.assertEqual(events.near_misses, int(not collision))
            self.assertEqual(Encounters().leads, 0)

    def test_light_crossing_once(self):
        events = Encounters()
        red = Traffic(light_id=2, light_state=0, light_m=0.2)
        self.assertFalse(events.crossed_red(red, 0))
        for _ in range(5):
            events.crossed_red(red, 0.3)
        self.assertEqual(events.red_violations, 1)

    def test_rewards_and_history(self):
        clear = Traffic()
        ped = Traffic(pedestrian_id=1, pedestrian_m=8)
        drive = base_reward(0.4, 6, 0, 0, clear)
        self.assertGreater(drive, base_reward(0, 0, 0, 0, clear))
        self.assertLess(base_reward(0.4, 6, 0, 0, ped), base_reward(0, 0, 0, 0, ped))
        reward = Reward()
        env = Obj(speed_mps=6, deviation_m=0.1, steps=1, index=1, route=range(100),
                  collision_id=0, traffic=ped, control=Obj(throttle=0.1, steer=0, brake=0))
        first = reward.score(env, drive)
        self.assertGreater(first["fear_penalty"], 0)
        self.assertAlmostEqual(first["reward"], drive + 0.1 * first["emotional_reward"]
                               - 0.05 * first["fear_penalty"])
        reward.score(env, -50)
        reward.reset()
        self.assertEqual(first, reward.score(env, drive))
