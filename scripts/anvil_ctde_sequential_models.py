"""Read-only admission of the five exact specialist snapshots."""
from pathlib import Path
from shutil import disk_usage
from hephaestus.schemas.anvil_ctde import ROLES
from anvil_stage_priority_models import open_regular,check_stream,validate_offline_index

def checkpoint_budget(manifest,rounds):
    # BF16 base payload -> FP32 weights (2x) + FP32 AdamW moments (4x).
    # All committed generations retained. Add 20% and 20 GB for transient files.
    if type(rounds) is not int or rounds<1 or set(manifest)!=set(ROLES):
        raise ValueError("invalid checkpoint budget inputs")
    total=sum(sum(item["bytes"] for item in entry["files"].values()) for entry in manifest.values())
    if total<=0:raise ValueError("empty base payload")
    return (6*total*rounds*12+9)//10+20_000_000_000

def require_scratch(root,manifest,rounds):
    need=checkpoint_budget(manifest,rounds)
    free=disk_usage(root).free
    if free<need:raise RuntimeError(f"checkpoint scratch insufficient: {free} < {need}")
    return {"minimum_free_bytes":need,"observed_free_bytes":free}

def verify_snapshot(manifest,role,spec,snapshot):
    entry=manifest[role]
    snapshot=Path(snapshot)
    if entry["model_id"]!=spec.model_id or entry["revision"]!=spec.revision:
        raise PermissionError("model manifest and registry differ")
    if snapshot.resolve(strict=True)!=snapshot or snapshot.name!=spec.revision:
        raise PermissionError("snapshot not canonical")
    for name,item in entry["files"].items():
        if Path(name).name!=name:raise ValueError("noncanonical model member")
        with open_regular(snapshot/name,item["bytes"]) as stream:
            check_stream(stream,item)
    validate_offline_index(snapshot,entry["files"])
    return True
