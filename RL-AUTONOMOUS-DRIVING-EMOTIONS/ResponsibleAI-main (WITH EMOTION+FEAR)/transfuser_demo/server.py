"""Run a private CARLA process for one demonstration."""
from contextlib import contextmanager
import os
from pathlib import Path
import signal
import shutil
import tempfile
import socket
import subprocess
import time

import carla

CARLA = Path(os.environ.get("CARLA_ROOT", Path(__file__).resolve().parents[3] / "CARLA_0.9.15")).resolve()


def private_binary(folder):
    # Mirror the pilot's per-run Vulkan settings without editing shared CARLA files.
    project = folder / "CarlaUE4"
    binary = Path("CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping")
    (folder / binary.parent).mkdir(parents=True)
    shutil.copy2(CARLA / binary, folder / binary)
    for entry in ("Engine", "CarlaUE4/Content", "CarlaUE4/Plugins",
                  "CarlaUE4/AssetRegistry.bin", "CarlaUE4/CarlaUE4.uproject"):
        (folder / entry).symlink_to(CARLA / entry)
    shutil.copytree(CARLA / "CarlaUE4/Config", project / "Config")
    ini = project / "Config/DefaultEngine.ini"
    settings = ini.read_text().replace("Town10HD_Opt", "Town02")
    ini.write_text(settings + "\n[SystemSettings]\nr.Vulkan.EnableDefrag=0\n"
                   "r.Vulkan.EvictionLimitPercentage=100\nr.Streaming.PoolSize=512\n")
    return folder / binary


@contextmanager
def simulator(port, output):
    for number in range(port, port + 3):
        with socket.socket() as sock:
            try:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind(("127.0.0.1", number))
            except OSError as exc:
                raise RuntimeError(f"Port {number} unavailable. Choose a different --port.") from exc
    log = output / "carla.log"
    with log.open("w") as stream, tempfile.TemporaryDirectory(dir=output) as temp:
        binary = private_binary(Path(temp).resolve())
        process = subprocess.Popen(
            [str(binary), "CarlaUE4", "-quality-level=Epic", "-RenderOffScreen",
             "-benchmark", "-fps=20", "-prefernvidia",
             f"-carla-rpc-port={port}", "-nosound", "-nosplash"],
            cwd=temp, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline and process.poll() is None:
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=1):
                        pass
                    break
                except OSError:
                    time.sleep(0.5)
            else:
                raise RuntimeError(f"CARLA failed to start. Check {log}")
            client = carla.Client("127.0.0.1", port, 4)
            client.set_timeout(45.0)
            world = client.get_world()
            if not world.get_map().name.endswith("/Town02"):
                world = client.load_world("Town02")
            settings = world.get_settings()
            settings.synchronous_mode = True
            settings.fixed_delta_seconds = 0.05
            world.apply_settings(settings)
            world.set_weather(carla.WeatherParameters.ClearNoon)
            client.set_timeout(5.0)
            yield world
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
