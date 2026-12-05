"""Bounded original-model staging. Public HF payloads only, never overwrite a source.

Use on host-local scratch; persistent Global Volume writes are deliberately
not part of this helper. Every downloaded byte is bound to the committed
five-model manifest before it is admitted to a model loader.
"""
from pathlib import Path
from urllib.request import urlopen
from shutil import disk_usage
import os,json,re
from hashlib import sha256
from anvil_stage_priority_models import open_regular,check_stream,validate_offline_index
from hephaestus.schemas.anvil_ctde import ROLES,digest

MISSING=("controller","evaluator","judge")
MAX_BYTES=32_101_346_632
PRIORITY_DIR="anvil-priority-models-v1-d5193ac0f3c77d20"

def stage_missing(manifest,cache,*,download=urlopen):
    cache=Path(cache)
    if cache.resolve()!=cache or set(manifest)!=set(ROLES):
        raise PermissionError("canonical five-role staging root required")
    total=sum(sum(x["bytes"] for x in manifest[r]["files"].values()) for r in MISSING)
    if total!=MAX_BYTES:
        raise PermissionError("exact three-model transfer budget differs")
    if disk_usage(cache.parent).free<total+1_000_000_000:
        raise RuntimeError("insufficient scratch for exact public model payloads")
    cache.mkdir(mode=0o700,parents=True,exist_ok=True)
    for role in MISSING:
        entry=manifest[role]
        if not re.fullmatch(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+",entry["model_id"]) or not re.fullmatch(r"[a-f0-9]{40}",entry["revision"]):
            raise ValueError("invalid pinned model identity")
        snapshot=cache/("models--"+entry["model_id"].replace("/","--"))/"snapshots"/entry["revision"]
        snapshot.mkdir(parents=True,exist_ok=True)
        if snapshot.resolve()!=snapshot:
            raise PermissionError("snapshot path traverses link")
        for name,item in sorted(entry["files"].items()):
            if Path(name).name!=name or name.startswith(".") or not re.fullmatch(r"[A-Za-z0-9._-]+",name):
                raise ValueError("invalid model member")
            target=snapshot/name
            if target.exists() or target.is_symlink():
                with open_regular(target,item["bytes"]) as stream:
                    check_stream(stream,item)
                continue
            partial=snapshot/("."+name+".partial")
            # An incomplete previous transfer is not silently replaced.
            url=f"https://huggingface.co/{entry['model_id']}/resolve/{entry['revision']}/{name}"
            with download(url,timeout=60) as source,partial.open("xb") as dest:
                if getattr(source,"status",200)!=200:
                    raise RuntimeError("model transfer returned unexpected HTTP status")
                check_stream(source,item,dest)
                if source.read(1):raise ValueError("model payload exceeded pinned length")
                dest.flush();os.fsync(dest.fileno())
            # Destination must still be absent; no overwrite.
            os.link(partial,target,follow_symlinks=False)
            partial.unlink()
            with open_regular(target,item["bytes"]) as stream:
                check_stream(stream,item)
            print("CTDE_STAGE_FILE="+json.dumps({"role":role,"file":name,"bytes":item["bytes"],"sha256":item["sha256"]}),flush=True)
        validate_offline_index(snapshot,entry["files"])
    return {"schema":"anvil.ctde-local-staging.v1","model_manifest_ref":digest(manifest),
            "roles":list(MISSING),"payload_bytes":total,"all_bytes_verified":True}
