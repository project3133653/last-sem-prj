import unittest
from types import SimpleNamespace

from carla_env.driving import Traffic
from carla_env.rewards import Reward, base_reward, approach_excess, legitimate_wait
from config import FPS, PPO_PARAMS


def score_sequence(sequence, deviation=0):
    """Replay speed and hazard samples with fresh shaper state."""
    reward = Reward()
    env = SimpleNamespace(route=range(300), control=SimpleNamespace(steer=0, brake=0, throttle=0),
                          deviation_m=deviation, index=0, steps=0, collision_id=0)
    previous = 0
    position = 0
    for speed, traffic in sequence:
        env.steps += 1
        env.speed_mps = speed
        env.traffic = traffic
        env.control.throttle = 0.3 if speed else 0
        env.control.brake = int(speed == 0)
        position += speed / FPS
        env.index = int(position)
        base = base_reward(speed/FPS, speed, deviation, speed - previous, traffic)
        yield reward.score(env, base)
        previous = speed


def discounted(samples):
    return sum(PPO_PARAMS["gamma"]**i * s["reward"] for i, s in enumerate(samples))


class RewardAuditTests(unittest.TestCase):
    def test_legal_wait_is_neutral_and_never_profitable(self):
        red = Traffic(light_state=0, light_id=1, light_m=3)
        clear = Traffic()
        samples = list(score_sequence([(0, red)] * (30 * FPS)))
        self.assertTrue(all(-0.001 < s["reward"] <= 0 for s in samples))
        self.assertTrue(all(s["laziness"] == 0 for s in samples))
        self.assertGreater(discounted(samples), discounted(score_sequence([(0, clear)] * len(samples))))
        release = [(0, red)] * FPS + [(3, clear)] * FPS
        idle = [(0, red)] * FPS + [(0, clear)] * FPS
        self.assertGreater(discounted(score_sequence(release)), discounted(score_sequence(idle)))

    def test_wait_requires_nearby_blocker(self):
        self.assertFalse(legitimate_wait(Traffic(light_state=0, light_m=30), 0))
        self.assertFalse(legitimate_wait(Traffic(3, 6, -4), 0))
        self.assertTrue(legitimate_wait(Traffic(3, 6, 0), 0))
        self.assertTrue(legitimate_wait(Traffic(pedestrian_id=3, pedestrian_m=8), 0))

    def test_monotonic_lane_cost_and_symmetry(self):
        samples = [(5, Traffic())] * 60
        metrics = [list(score_sequence(samples, d))[-1] for d in (0, 0.1, 0.2, 1, 2)]
        for a, b in zip(metrics, metrics[1:]):
            self.assertLess(a["restlessness"], b["restlessness"])
            self.assertGreater(a["reward"], b["reward"])
        self.assertEqual(list(score_sequence(samples, -1)), list(score_sequence(samples, 1)))

    def test_signal_approach_and_yellow_dilemma(self):
        speed = 25 / 3.6
        for state in (0, 1):
            def cost(distance):
                return approach_excess(speed, Traffic(light_state=state, light_m=distance))
            self.assertEqual(cost(30), 0)
            self.assertGreater(cost(14), 0)
            self.assertGreater(cost(9.9), cost(10.1))
            self.assertLess(cost(9.9) - cost(10.1), 0.2)
            self.assertGreater(cost(8), cost(10))
        self.assertEqual(approach_excess(speed, Traffic(light_state=1, light_m=2)), 0)
        self.assertGreater(approach_excess(speed, Traffic(light_state=0, light_m=2)), 0)

    def test_closing_and_pedestrian_approach(self):
        self.assertEqual(approach_excess(6, Traffic(8, 6, 0)), 0)
        self.assertGreater(approach_excess(6, Traffic(8, 6, 5)), 0)
        walker = Traffic(pedestrian_id=2, pedestrian_m=16)
        self.assertGreater(approach_excess(7, walker), approach_excess(3, walker))
        slow = list(score_sequence([(3, walker)] * 10))[-1]
        fast = list(score_sequence([(7, walker)] * 10))[-1]
        self.assertGreater(slow["reward"], fast["reward"])

    def test_collision_priority_and_red_on_final_tick(self):
        def score(outcome, crossed=False):
            return base_reward(0.4, 6, 0, 0, Traffic(), crossed, outcome)
        self.assertLess(score("collision"), score("running", True))
        self.assertLess(score("success", True), 0)
        self.assertGreater(score("success"), score("timeout"))

    def test_emotion_fear_and_weights(self):
        safe = list(score_sequence([(5, Traffic())] * 20))[-1]
        risk = list(score_sequence([(5, Traffic(1, 4, 5))] * 20))[-1]
        self.assertLess(safe["fear_penalty"], risk["fear_penalty"])
        self.assertGreater(safe["emotional_reward"], risk["emotional_reward"])
        for sample in (safe, risk):
            self.assertAlmostEqual(sample["reward"], sample["base_reward"]
                                   + 0.10 * sample["emotional_reward"] - 0.05 * sample["fear_penalty"])

