"""Build the CTDE package overlay and exercise two-rank Gloo on the exact image."""
from pathlib import Path
from tempfile import TemporaryDirectory
from hashlib import sha256
import os,json,subprocess,sys
from anvil_build_overlay import package_overlay,IMAGE
from anvil_live_pod_gateway import wheel_hashes,check_wheel

ROOT=Path(__file__).resolve().parents[1]
def build(wheels,destination):
    locks=["requirements-anvil-live.lock","requirements-anvil-constrained-cpu.lock"]
    remaining=wheel_hashes(b"".join((ROOT/x).read_bytes() for x in locks))
    count=len(remaining)
    for path in sorted(wheels.iterdir()):
        if path.is_symlink() or not path.is_file():raise ValueError("invalid wheelhouse entry")
        check_wheel(path.name,path.read_bytes(),remaining)
    if remaining:raise ValueError("missing locked wheels")
    uid,gid=os.getuid(),os.getgid()
    with TemporaryDirectory(prefix="ctde-image-overlay-") as work:
        root=Path(work)
        base=["docker","run","--rm","--platform","linux/amd64","--network","none",
              "--user",f"{uid}:{gid}","--workdir","/repo","--entrypoint","python",
              "-e","HOME=/tmp","-e","PYTHONNOUSERSITE=1","-e","PYTHONDONTWRITEBYTECODE=1",
              "-e","OMP_NUM_THREADS=1","-e","OPENBLAS_NUM_THREADS=1","-e","GLOO_SOCKET_IFNAME=lo",
              "-v",f"{wheels}:/wheels:ro","-v",f"{ROOT}:/repo:ro","-v",f"{root}:/out"]
        cmd=base+[IMAGE,"-m","pip","--isolated","--disable-pip-version-check","install",
            "--target","/out/overlay","--no-index","--find-links","/wheels","--no-cache-dir",
            "--require-hashes","--no-deps","--only-binary=:all:","--no-compile"]
        for lock in locks:cmd+=["-r","/repo/"+lock]
        subprocess.run(cmd,check=True)
        runtime=base+["-e","PYTHONPATH=/out/overlay:/repo/src",IMAGE]
        subprocess.run(runtime+["-m","pip","check"],check=True)
        subprocess.run(runtime+["/repo/scripts/anvil_ctde_effective_environment.py","/out/overlay"],check=True)
        # Static single-node rendezvous must not resolve the isolated container hostname.
        subprocess.run(runtime+["-m","torch.distributed.run","--nnodes=1","--node-rank=0","--rdzv-backend=static",
                "--master-addr=127.0.0.1","--master-port=29500","--nproc-per-node=2","--max-restarts=0",
                "/repo/scripts/qualify_anvil_ctde_distributed.py","--cpu-fixture","--root","/out/distributed"],check=True,timeout=420)
        expanded=package_overlay(root/"overlay",destination,uid=uid,gid=gid)
    print("CTDE_PREBUILT_OVERLAY="+json.dumps({"sha256":sha256(destination.read_bytes()).hexdigest(),
          "bytes":destination.stat().st_size,"expanded_bytes":expanded,"locked_wheels":count,
          "exact_image":IMAGE,"gloo_fixture_passed":True},sort_keys=True),flush=True)
if __name__=="__main__":build(Path(sys.argv[1]).resolve(strict=True),Path(sys.argv[2]).resolve())
