"""Launch one private server, including its child processes, per command."""
import os
import shutil
import signal
import tempfile
import socket
import subprocess
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

import carla

from config import CARLA_ROOT, FPS


def town_launcher(root, directory, town):
    """Keep the packaged assets in place and isolate the startup map setting."""
    project = directory / "CarlaUE4"
    binary = Path("CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping")
    (directory / binary.parent).mkdir(parents=True)
    shutil.copy2(root / binary, directory / binary)
    for name in ("Engine", "CarlaUE4/Content", "CarlaUE4/Plugins",
                 "CarlaUE4/AssetRegistry.bin", "CarlaUE4/CarlaUE4.uproject"):
        (directory / name).symlink_to(root / name)
    shutil.copytree(root / "CarlaUE4/Config", project / "Config")
    ini = project / "Config/DefaultEngine.ini"
    ini.write_text(ini.read_text().replace("Town10HD_Opt", town))
    # Limit texture streaming and avoid defrag on this GPU. Scope settings to
    # this launch, leaving the shared simulator configuration untouched.
    with ini.open("a") as settings:
        settings.write("\n[SystemSettings]\nr.Vulkan.EnableDefrag=0\n"
                       "r.Vulkan.EvictionLimitPercentage=100\nr.Streaming.PoolSize=512\n")
    return directory / binary


@contextmanager
def simulator(args):
    # Only retry entry. Replaying a failure after yield would repeat training.
    with ExitStack() as stack:
        for attempt in range(2):
            _check_ports(args.port)
            try:
                session = stack.enter_context(_server_session(args))
                break
            except (TimeoutError, RuntimeError) as error:
                log = args.output_dir / "server.log"
                if attempt:
                    raise RuntimeError(f"CARLA startup failed twice. See {log}: {error}") from error
                failed_log = log.with_name("server.startup-1.log")
                log.rename(failed_log)
                print(f"CARLA startup failed ({error}). Retrying once. See {failed_log}")
        yield session


def _check_ports(base_port):
    for port in (base_port, base_port + 1, base_port + 2, base_port + 6000):
        with socket.socket() as sock:
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                raise RuntimeError(f"Port {port} in use. Select another --port.")


@contextmanager
def _server_session(args):
    root = Path(os.environ.get("CARLA_ROOT", CARLA_ROOT)).resolve()
    with tempfile.TemporaryDirectory(dir=args.output_dir.resolve()) as temp, \
            (args.output_dir / "server.log").open("w") as log:
        binary = town_launcher(root, Path(temp), args.town)
        process = subprocess.Popen([str(binary), "CarlaUE4", "-quality-level=Epic",
                                    "-RenderOffScreen", "-benchmark", f"-fps={FPS}",
                                    "-prefernvidia", f"-carla-world-port={args.port}"],
                                   start_new_session=True, stdout=log, stderr=subprocess.STDOUT)
        try:
            # CARLA's RPC client may keep a failed connection after early startup.
            for _ in range(60):
                if process.poll() is not None:
                    raise RuntimeError("CARLA exited during startup. See server.log")
                with socket.socket() as sock:
                    if sock.connect_ex(("127.0.0.1", args.port)) == 0:
                        break
                time.sleep(1)
            else:
                raise TimeoutError("CARLA unavailable. See server.log")
            client = carla.Client("127.0.0.1", args.port)
            client.set_timeout(30.0)
            print("CARLA", client.get_server_version(), "loading", args.town)
            world = client.get_world()
            if world.get_map().name.split("/")[-1] != args.town:
                print("Switching from", world.get_map().name)
                world = client.load_world(args.town)
            loaded = world.get_map().name.split("/")[-1]
            if loaded != args.town:
                raise RuntimeError(f"Requested {args.town}, CARLA loaded {loaded}")
            print("Verified CARLA map", loaded)
            client.set_timeout(6.0)
            settings = world.get_settings()
            settings.synchronous_mode = True
            settings.fixed_delta_seconds = 1 / FPS
            world.apply_settings(settings)
            try:
                yield client, world
            finally:
                settings.synchronous_mode = False
                settings.fixed_delta_seconds = None
                if process.poll() is None:
                    world.apply_settings(settings)
        finally:
            # Bound shutdown time even if UE4 hangs while releasing GPU resources.
            try:
                os.killpg(process.pid, signal.SIGTERM)
                for _ in range(25):
                    process.poll()
                    time.sleep(0.2)
                    os.killpg(process.pid, 0)
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
