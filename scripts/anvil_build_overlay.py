"""Prepare the hash-locked package overlay in the pinned image on CPU."""

import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory

from anvil_live_pod_gateway import MAX_OVERLAY_EXPANDED, MAX_SETUP, check_wheel, wheel_hashes

ROOT = Path(__file__).resolve().parents[1]
IMAGE = "runpod/pytorch@sha256:4d1721e62b56d345c83b4fd6090664be6daf9312caab5b2e76f23d8231941851"
LOCK = ROOT / "requirements-anvil-live.lock"
LOCK_HASH = "01dd1ff5af4241ac9b6f97f02009dcf21f30836fb3fa1687576eeece96d93c92"


def package_overlay(overlay, destination, *, uid, gid):
    expanded_bytes = 0
    with destination.open("xb") as output, gzip.GzipFile(filename="", mode="wb", fileobj=output, mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w") as archive:
            for path in sorted(overlay.rglob("*")):
                info = archive.gettarinfo(path, arcname=path.relative_to(overlay).as_posix())
                if info.uid != uid or info.gid != gid:
                    raise PermissionError("overlay entry is not owned by the build runner")
                if not (info.isdir() or info.isfile()):
                    raise ValueError("unexpected special overlay entry")
                expanded_bytes += info.size
                if expanded_bytes > MAX_OVERLAY_EXPANDED:
                    raise ValueError("expanded overlay exceeds bound")
                info.uid = info.gid = info.mtime = 0
                info.uname = info.gname = ""
                if info.isfile():
                    with path.open("rb") as content:
                        archive.addfile(info, content)
                else:
                    archive.addfile(info)
    if destination.stat().st_size > MAX_SETUP:
        raise ValueError("compressed overlay exceeds bound")
    return expanded_bytes


def build_overlay(wheels, destination):
    lock = LOCK.read_bytes()
    if hashlib.sha256(lock).hexdigest() != LOCK_HASH:
        raise PermissionError("reviewed lock differs")
    remaining = wheel_hashes(lock)
    locked_count = len(remaining)
    for path in sorted(wheels.iterdir()):
        if path.is_symlink() or not path.is_file():
            raise ValueError("unexpected wheelhouse entry")
        check_wheel(path.name, path.read_bytes(), remaining)
    if remaining:
        raise ValueError("missing locked wheels")

    uid, gid = os.geteuid(), os.getegid()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".anvil-overlay-output-", dir=destination.parent) as output:
        candidate = Path(output) / "overlay.tar.gz"
        with TemporaryDirectory(prefix="anvil-overlay-build-") as work:
            root = Path(work)
            # The only writable bind mount must remain removable by this host user.
            base = [
                "docker", "run", "--rm", "--platform", "linux/amd64", "--network", "none",
                "--user", f"{uid}:{gid}", "--workdir", "/repo", "--entrypoint", "python",
                "-e", "PYTHONNOUSERSITE=1",
                "-v", f"{wheels}:/wheels:ro", "-v", f"{ROOT}:/repo:ro", "-v", f"{root}:/out",
            ]
            subprocess.run(base + [
                IMAGE, "-m", "pip", "--isolated", "--disable-pip-version-check", "install",
                "--target", "/out/overlay", "--no-index", "--find-links", "/wheels", "--no-cache-dir",
                "--require-hashes", "--no-deps", "--only-binary=:all:", "--no-compile",
                "-r", "/repo/requirements-anvil-live.lock",
            ], check=True)
            runtime = base + ["-e", "PYTHONPATH=/out/overlay", "-e", "PYTHONDONTWRITEBYTECODE=1", IMAGE]
            subprocess.run(runtime + ["-m", "pip", "check"], check=True)
            subprocess.run(runtime + [
                "/repo/scripts/anvil_effective_environment.py", "/repo/requirements-anvil-live.lock",
                "/out/effective.json", "/out/overlay",
            ], check=True)
            expected = json.loads((ROOT / "configs/research/anvil_runtime_image_qualification.json").read_bytes())
            actual = json.loads((root / "effective.json").read_bytes())
            if actual != expected:
                diff = {
                    name: {"expected": expected["packages"].get(name), "actual": actual["packages"].get(name)}
                    for name in sorted(actual["packages"].keys() | expected["packages"].keys())
                    if actual["packages"].get(name) != expected["packages"].get(name)
                }
                print("ANVIL_OVERLAY_ENV_DIFF=" + json.dumps(diff, sort_keys=True), flush=True)
                raise RuntimeError("CPU package overlay differs from reviewed environment")
            expanded_bytes = package_overlay(root / "overlay", candidate, uid=uid, gid=gid)
        candidate.replace(destination)

    return {
        "bytes": destination.stat().st_size,
        "expanded_bytes": expanded_bytes,
        "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
        "effective_packages": len(actual["packages"]),
        "locked_wheels": locked_count,
        "build_uid": uid,
        "build_gid": gid,
        "temporary_cleanup_verified": True,
    }


if __name__ == "__main__":
    result = build_overlay(Path(sys.argv[1]).resolve(strict=True), Path(sys.argv[2]).resolve())
    print("ANVIL_PREBUILT_OVERLAY=" + json.dumps(result, sort_keys=True), flush=True)
