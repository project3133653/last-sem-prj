import os
import sys
from types import SimpleNamespace
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pygame

MAIN = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(MAIN / "ppo_vigilance"), str(MAIN.parent / "ResponsibleAI-improved")]
from v3_live import Viewer


class ViewerTest(unittest.TestCase):
    def test_controls_and_case_pair(self):
        # Use the SDL dummy driver and synthetic data only.
        with patch.dict(os.environ, {"SDL_VIDEODRIVER":"dummy"}):
            pygame.display.init()
            try:
                car = SimpleNamespace(image=np.zeros((560, 1120, 3), np.uint8),
                                      speed_mps=0., steps=0, progress_m=0.)
                viewer = Viewer(car, {})
                viewer.draw()
                self.assertEqual(viewer.handle(None), "hold")
                initial = viewer.cases[0]
                self.assertEqual(initial.family, "truck")
                for key, mode in [(pygame.K_SPACE, "drive"), (pygame.K_SPACE,"hold"),
                                  (pygame.K_a, "reset"), (pygame.K_r, "reset")]:
                    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=key))
                    self.assertEqual(viewer.handle(None), mode)
                self.assertEqual(viewer.variant,"A")
                self.assertEqual(initial,viewer.cases[viewer.index])
                viewer.draw(dict(action=0, requested_kmh=0, command_brake=1.),dict(status="pass"))
                pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE))
                self.assertEqual(viewer.handle(dict(status="pass")), "reset")
                self.assertEqual(viewer.variant,"B")
                pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RIGHT))
                self.assertEqual(viewer.handle(None), "reset")
                self.assertFalse(viewer.cases[viewer.index].hazard)
                pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_t))
                self.assertEqual(viewer.handle(None), "reset")
                self.assertEqual((viewer.cases[viewer.index].family, viewer.variant), ("lead","A"))
                viewer.advance_at = 0.
                self.assertEqual(viewer.handle(dict(status="pass")), "reset")
                self.assertEqual((viewer.cases[viewer.index].family, viewer.variant), ("lead","B"))
                self.assertEqual([viewer.cases[i].family for i, v in viewer.tour if v=="A"],
                                 ["walk", "run", "gap", "blackout", "retreat", "truck", "signal"])
                pygame.event.post(pygame.event.Event(pygame.QUIT))
                self.assertEqual(viewer.handle(None), "quit")
            finally:
                pygame.display.quit()

    def test_dashboard_shows_the_retained_vigilance_during_post_crossing_checks(self):
        with patch.dict(os.environ, {"SDL_VIDEODRIVER": "dummy"}):
            pygame.display.init()
            try:
                car = SimpleNamespace(image=np.zeros((560, 1120, 3), np.uint8),
                                      speed_mps=3., steps=200, progress_m=45.,
                                      vigilance_hud=(0., False, False))
                viewer = Viewer(car, {"B": object()})
                info = dict(action=1, command_brake=0., dynamic_speed=True,
                            target_kmh=12., speed_limited=False, control_reason="request",
                            recovery_enabled=True, recovery_phase="clear",
                            post_clear_vigilance=.18)
                with patch.object(viewer, "text", wraps=viewer.text) as text:
                    viewer.draw(info)
                    labels = [call.args[0] for call in text.call_args_list]
                self.assertIn("Retained vigilance", labels)
                self.assertIn("18%", labels)
                self.assertIn("Recovery   Post-crossing check", labels)
            finally:
                pygame.display.quit()

    def test_v4_single_policy_replay(self):
        with patch.dict(os.environ, {"SDL_VIDEODRIVER": "dummy"}):
            pygame.display.init()
            try:
                car = SimpleNamespace(image=np.zeros((560, 1120, 3), np.uint8),
                                      speed_mps=0., steps=0, progress_m=0.)
                viewer = Viewer(car, {"B": object()}, version=4)
                viewer.draw()
                initial = viewer.cases[viewer.index]
                self.assertEqual(initial.family, "signal")
                outcome = dict(status="pass")
                for key, result, mode in [
                    (pygame.K_a, None, "hold"),
                    (pygame.K_SPACE, None, "drive"),
                    (pygame.K_SPACE, outcome, "reset"),
                    (pygame.K_t, None, "reset"),
                ]:
                    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=key))
                    self.assertEqual(viewer.handle(result), mode)
                    self.assertEqual(viewer.variant, "B")
                    self.assertEqual(viewer.cases[viewer.index], initial)
                viewer.advance_at = 0.
                self.assertEqual(viewer.handle(outcome), "reset")
                self.assertEqual(viewer.cases[viewer.index].family, "lead")
            finally:
                pygame.display.quit()
