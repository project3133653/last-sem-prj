import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call

from carla_env.scenarios import Scenario


class ScenarioCleanupTests(unittest.TestCase):
    def setUp(self):
        self.env = SimpleNamespace(world=Mock(), manager=Mock())
        self.env.manager.get_port.return_value = 8010

    def test_walker_and_scripted_lead_with_manager(self):
        for role in ("walker", "lead"):
            with self.subTest(role=role):
                scenario = Scenario(self.env, 104)
                actor = SimpleNamespace(is_alive=True, destroy=Mock())
                setattr(scenario, role, actor)
                scenario.actors.append(actor)
                scenario.close()
                scenario.close()
                actor.destroy.assert_called_once_with()
                self.assertEqual(scenario.actors, [])
        self.env.manager.get_port.assert_not_called()
        self.env.world.tick.assert_not_called()

    def test_traffic_unregisters_before_destruction(self):
        self.env.mode = "traffic"
        self.env.args = SimpleNamespace(vehicles=1)
        self.env.map = Mock()
        point = Mock()
        point.location.distance.return_value = 30
        self.env.map.get_spawn_points.return_value = [point]
        self.env.route = [Mock()]
        car = Mock(is_alive=True)
        self.env.world.try_spawn_actor.return_value = car
        order = Mock()
        order.attach_mock(car, "car")
        order.attach_mock(self.env.world.tick, "tick")
        scenario = Scenario(self.env, 105)
        scenario.spawn()
        scenario.close()
        scenario.close()
        self.assertEqual(order.mock_calls, [
            call.car.set_autopilot(True, 8010),
            call.car.set_autopilot(False, 8010),
            call.tick(),
            call.car.destroy(),
        ])
