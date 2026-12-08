"""Build the exact source/dependency loadout on CPU; no provider credentials."""
import argparse,json,os,subprocess
from hashlib import sha256
from pathlib import Path
from anvil_live_pod_gateway import extract_source,extract_overlay
from hephaestus.storage.verified import canonical_bytes

OVERLAY_SHA="4b7043bccd015f2496a32d8dc9f466af0e720aebec3fcd2747960146f4196909"
ROOT=Path(__file__).resolve().parents[1]
def stage(context,overlay):
    from anvil_ctde_sequential_control import source_archive
    context.mkdir(mode=0o700,parents=True,exist_ok=False)
    source=source_archive();deps=overlay.read_bytes()
    if sha256(deps).hexdigest()!=OVERLAY_SHA:raise PermissionError("qualified overlay differs")
    commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    if commit!=os.environ["GITHUB_SHA"]:raise PermissionError("source checkout differs")
    manifest={"schema":"anvil.ctde-baked-runtime.v1","source_commit":commit,
        "source_sha256":sha256(source).hexdigest(),"overlay_sha256":OVERLAY_SHA,
        "lock_sha256":sha256((ROOT/"requirements-anvil-live.lock").read_bytes()).hexdigest()}
    (context/"source.tar.gz").write_bytes(source)
    (context/"overlay.tar.gz").write_bytes(deps)
    (context/"runtime.json").write_bytes(canonical_bytes(manifest))
    # The bootstrap extractor is standard library only. Nothing outside the
    # whitelisted archive and CPU-qualified dependency artifact enters the image.
    (context/"extract.py").write_bytes((ROOT/"scripts/anvil_live_pod_gateway.py").read_bytes())
    print("CTDE_IMAGE_BUILD_INPUT="+json.dumps(manifest,sort_keys=True),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("context",type=Path);p.add_argument("overlay",type=Path)
    a=p.parse_args();stage(a.context,a.overlay)
