"""Test the native camera optics from one metre behind the archived pose."""
from pathlib import Path
from queue import Queue
import sys

import carla
from PIL import Image
import numpy as np

import capture
from carla_env.occlusion import visibility
from carla_env.state_commons import xy
from carla_env.wrappers import sensor_transforms


class BacksetCar(capture.DiagnosticCar):
    def _snapshot(self, frame):
        obs = super()._snapshot(frame)
        if self.steps == 170:
            blueprint = self.world.get_blueprint_library().find("sensor.camera.instance_segmentation")
            blueprint.set_attribute("fov", "90")
            blueprint.set_attribute("image_size_x", "160")
            blueprint.set_attribute("image_size_y", "80")
            mount = sensor_transforms["dashboard"]
            backset = carla.Transform(carla.Location(x=mount.location.x - 1.,
                                                   y=mount.location.y, z=mount.location.z),
                                      mount.rotation)
            self.probe_sensor = self.world.spawn_actor(blueprint, backset, attach_to=self.ego)
            self.sensors.append(self.probe_sensor)
            self.probe_frames = Queue()
            self.probe_sensor.listen(self.probe_frames.put)
        return obs


def sample(car, env):
    tick, frame = car.steps, car.diagnostic_frame
    mask = car._frame(car.probe_frames, frame)
    walker, = [c.walker for c in car.scenario.crossings]
    pos, vel = xy(walker.get_location()), xy(walker.get_velocity())
    start = max(0, car.index - 10)
    wp, site_m, lateral_m = car.path.project(pos, start)
    centre = car.path.points[wp] + car.path.unit[wp] * (site_m - car.path.distance[wp])
    outward_mps = float((pos - centre) @ vel) / max(lateral_m, 1.e-6)
    conflicts = car.path.walker_conflict(pos, vel, start, wp, site_m, lateral_m)
    matched = visibility(mask, car.probe_sensor.get_transform().get_inverse_matrix(),
                         car.scenario.parked + [walker])[walker.id]
    Image.fromarray(mask).save(capture.ROOT / f"tick-{tick}-visibility-90-backset-raw.png")
    return dict(tick=tick, frame=frame, native_walker_pixels=car.visibility[walker.id],
                observer_walker_pixels=matched, observer_fov=90, camera_backset_m=1.,
native_pedestrian_tag_pixels=int((car.diagnostic_mask[...,0]==12).sum()),
observer_pedestrian_tag_pixels=int((mask[...,0]==12).sum()),
                lateral_m_logging_only=lateral_m, outward_mps_logging_only=outward_mps,
                conflicts_logging_only=bool(conflicts), dropout_active=car.track_missing)


if __name__ == "__main__":
    capture.ROOT = Path(__file__).resolve().parent / "backset-90-validated"
    capture.ROOT.mkdir()
    capture.CaptureCar = BacksetCar
    capture.CAPTURE_TICKS = tuple(range(193, 210))
    capture.capture = sample
    # The observation-only probe is absent from the encoded state and controls.
    capture.main()
