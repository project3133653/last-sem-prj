"""Launch the Linux CARLA baseline server directly in Town02."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile


def main():
    default_root = Path(__file__).resolve().parents[2] / "CARLA_0.9.15"
    root = Path(os.environ.get("CARLA_ROOT", default_root)).expanduser().resolve()
    source = root / "CarlaUE4"
    binary = Path("Binaries/Linux/CarlaUE4-Linux-Shipping")
    if not (source / binary).is_file():
        raise SystemExit(f"Set CARLA_ROOT to the CARLA installation. Missing {source / binary}")

    # The packaged server ignores command-line map overrides. It resolves
    # Config relative to its executable, so share the assets and isolate those two.
    with tempfile.TemporaryDirectory(prefix="baseline-town02-") as directory:
        runtime = Path(directory)
        (runtime / "Engine").symlink_to(root / "Engine")
        project = runtime / "CarlaUE4"
        (project / binary).parent.mkdir(parents=True)
        shutil.copy2(source / binary, project / binary)
        for name in ("AssetRegistry.bin", "CarlaUE4.uproject", "Content", "Plugins"):
            (project / name).symlink_to(source / name)
        shutil.copytree(source / "Config", project / "Config")
        config = project / "Config/DefaultEngine.ini"
        config.write_text(config.read_text().replace("Town10HD_Opt", "Town02"))

        # Low quality crashed in the UE4 render thread even on a fresh Town02.
        server = subprocess.run(
            [project / binary, "CarlaUE4", "-quality-level=Epic", "-windowed",
             "-ResX=800", "-ResY=600"],
            cwd=root,
        )
        return server.returncode


if __name__ == "__main__":
    raise SystemExit(main())
