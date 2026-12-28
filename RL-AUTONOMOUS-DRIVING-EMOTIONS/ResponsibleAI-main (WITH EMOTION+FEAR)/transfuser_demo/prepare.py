"""Install the CARLA Garage demo locally. Run with carla-ppo only."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / "local"
MODEL = LOCAL / "pretrained_models/all_towns"
REV = "48e6a6dbcb133220333bd65e242fbc2b492bb15b"
ARCHIVE = "https://s3.eu-central-1.amazonaws.com/avg-projects-2/garage_2/models/pretrained_models.zip"
CHECKSUMS = {
    "config.json": "895e3e9704ceda443169ca32aaef2712b1becf2d42473d7273071ec6ceda113e",
    "model_0030_0.pth": "d6fbdc28f7398354beadc7cf6765d866457c957f7b470c88ba206e73311a3b44",
}


def verify():
    for name, expected in CHECKSUMS.items():
        digest = hashlib.sha256()
        with (MODEL / name).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"Wrong checksum for {name}")
        print("Verified", name)


def fetch(url, path, *options):
    subprocess.run(["curl", "-fsSL", "--retry", "3", "--connect-timeout", "20",
                    *options, url, "-o", str(path)], check=True)


def weights(tmp):
    # The zip contains six checkpoints. Fetch the directory and one checkpoint.
    path = tmp / "models.zip"
    size = 2686570563
    with path.open("wb") as archive:
        for start, end in [(size - 65536, size), (1790442924, 2238609337)]:
            part = tmp / "part"
            fetch(ARCHIVE, part, "--range", f"{start}-{end-1}")
            if part.stat().st_size != end - start:
                raise ValueError("Unexpected archive size")
            archive.seek(start)
            with part.open("rb") as src:
                shutil.copyfileobj(src, archive)
    MODEL.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as archive:
        for name in CHECKSUMS:
            archive.extract("pretrained_models/all_towns/" + name, LOCAL)


def source(tmp):
    path = tmp / "garage.tar.gz"
    fetch(f"https://codeload.github.com/autonomousvision/carla_garage/tar.gz/{REV}", path)
    (LOCAL / "team_code").mkdir(exist_ok=True)
    with tarfile.open(path) as archive:
        for entry in archive:
            rel = Path(entry.name).relative_to(f"carla_garage-{REV}")
            if entry.isfile() and (str(rel) == "LICENSE" or
                                   (str(rel.parent) == "team_code" and rel.suffix == ".py")):
                (LOCAL / rel).write_bytes(archive.extractfile(entry).read())


def adapt_source():
    # Standalone execution supplies the global plan and sensor frames directly.
    # Keep the original inference, filtering, and control methods.
    path = LOCAL / "team_code/sensor_agent.py"
    text = path.read_text()
    if "class SensorAgent(autonomous_agent.AutonomousAgent)" in text:
        text = text.replace("from leaderboard.autoagents import autonomous_agent", "")
        text = text.replace("class SensorAgent(autonomous_agent.AutonomousAgent):", "class SensorAgent:")
        text = text[:text.index("    self.track = autonomous_agent")] + text[text.index("    if self.IS_BENCH2DRIVE:"):]
        text = text.replace("map_location=self.device)", "map_location='cpu', weights_only=True)")
        path.write_text(text)
    # The full driving checkpoint already contains the image encoder.
    path = LOCAL / "team_code/transfuser.py"
    path.write_text(path.read_text().replace("pretrained=True, features_only=True",
                                             "pretrained=False, features_only=True"))


if __name__ == "__main__":
    if os.environ.get("CONDA_DEFAULT_ENV") != "carla-ppo":
        sys.exit("Activate carla-ppo first")
    LOCAL.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=LOCAL) as tmp:
        if not all((MODEL / name).exists() for name in CHECKSUMS):
            weights(Path(tmp))
        verify()
        if not (LOCAL / "team_code/sensor_agent.py").exists():
            source(Path(tmp))
    adapt_source()
    if not (LOCAL / "packages/timm").is_dir():
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--target",
                        str(LOCAL / "packages"), "-r", str(ROOT / "requirements-demo.txt")], check=True)
