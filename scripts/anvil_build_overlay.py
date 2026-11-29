"""Prepare hash-locked package overlay in the exact pinned image, on CPU only."""
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib,json,os,subprocess,sys,tarfile

from anvil_live_pod_gateway import wheel_hashes,check_wheel,MAX_SETUP,MAX_OVERLAY_EXPANDED

ROOT=Path(__file__).resolve().parents[1]
IMAGE="runpod/pytorch@sha256:4d1721e62b56d345c83b4fd6090664be6daf9312caab5b2e76f23d8231941851"
LOCK=ROOT/"requirements-anvil-live.lock"
LOCK_HASH="01dd1ff5af4241ac9b6f97f02009dcf21f30836fb3fa1687576eeece96d93c92"


def main():
    wheels=Path(sys.argv[1]).resolve(strict=True)
    dest=Path(sys.argv[2]).resolve()
    lock=LOCK.read_bytes()
    if hashlib.sha256(lock).hexdigest()!=LOCK_HASH:
        raise PermissionError("reviewed lock differs")
    remaining=wheel_hashes(lock)
    for path in sorted(wheels.iterdir()):
        if path.is_symlink() or not path.is_file():
            raise ValueError("unexpected wheelhouse entry")
        check_wheel(path.name,path.read_bytes(),remaining)
    if remaining:
        raise ValueError("missing locked wheels")
    with TemporaryDirectory(prefix="anvil-overlay-build-") as work:
        root=Path(work)
        # No Docker build/push, no provider credentials and no network in this container.
        base=["docker","run","--rm","--network","none","--entrypoint","python",
              "-v",str(wheels)+":/wheels:ro","-v",str(ROOT)+":/repo:ro",
              "-v",str(root)+":/out"]
        subprocess.run(base+[IMAGE,"-m","pip","--isolated","--disable-pip-version-check","install",
            "--target","/out/overlay","--no-index","--find-links","/wheels","--no-cache-dir",
            "--require-hashes","--no-deps","--only-binary=:all:","--no-compile",
            "-r","/repo/requirements-anvil-live.lock"],check=True)
        runtime=base+["-e","PYTHONPATH=/out/overlay","-e","PYTHONDONTWRITEBYTECODE=1",IMAGE]
        subprocess.run(runtime+["-m","pip","check"],check=True)
        subprocess.run(runtime+["/repo/scripts/anvil_effective_environment.py",
            "/repo/requirements-anvil-live.lock","/out/effective.json"],check=True)
        expected=json.loads((ROOT/"configs/research/anvil_runtime_image_qualification.json").read_bytes())
        actual=json.loads((root/"effective.json").read_bytes())
        if actual!=expected:
            diff={k:{"expected":expected["packages"].get(k),"actual":actual["packages"].get(k)}
                  for k in sorted(set(actual["packages"])|set(expected["packages"]))
                  if actual["packages"].get(k)!=expected["packages"].get(k)}
            print("ANVIL_OVERLAY_ENV_DIFF="+json.dumps(diff,sort_keys=True),flush=True)
            raise RuntimeError("CPU package overlay differs from reviewed environment")
        overlay=root/"overlay"
        dest.parent.mkdir(parents=True,exist_ok=True)
        total=0
        with tarfile.open(dest,"w:gz") as archive:
            for p in sorted(overlay.rglob("*")):
                if p.is_symlink() or not (p.is_file() or p.is_dir()):
                    raise ValueError("unexpected special overlay entry")
                if p.is_file():
                    total+=p.stat().st_size
                    if total>MAX_OVERLAY_EXPANDED:
                        raise ValueError("expanded overlay exceeds bound")
                archive.add(p,arcname=p.relative_to(overlay).as_posix(),recursive=False)
        if dest.stat().st_size>MAX_SETUP:
            raise ValueError("compressed overlay exceeds bound")
        print("ANVIL_PREBUILT_OVERLAY="+json.dumps({"bytes":dest.stat().st_size,"expanded_bytes":total,
            "sha256":hashlib.sha256(dest.read_bytes()).hexdigest(),"effective_packages":len(actual["packages"])}),flush=True)
if __name__=="__main__":
    main()
