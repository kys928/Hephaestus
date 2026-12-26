"""Read-only, bounded runtime assembly for an externally supervised evaluation.

No GPU allocation, provider credentials, training or promotion. Caller must
supply an independently supervised lease and durable evidence sink.
"""
from datetime import datetime, timezone
from pathlib import Path
from shutil import disk_usage
import json
import os
from hephaestus.schemas.anvil_ctde import ROLES, digest
from hephaestus.production.original_cuda_identity import verified_original_roles, registry_digest
from hephaestus.production.anvil_ctde_sequential import SequentialSpecialists
from hephaestus.training.anvil_sequential import SequentialRuntime
from hephaestus.training.anvil_ctde_checkpoint import checkpoint_inventory
from hephaestus.providers.runpod.global_volume import GlobalVolumeConfig, global_role_archive_source
from anvil_ctde_sequential_stage import stage_cached_population
from anvil_ctde_sequential_export import parallel_transfer, hash_file, safe_relative
from anvil_posthoc_eval_20261226 import freeze, TRAINED, RECOVERY
ROOT=Path(__file__).resolve().parents[1]
GLOBAL="cmw51pjsk000007l9a0mv1jga"

def stage_trained(source, destination, deadline):
    """Use only model shards, not optimizer/RNG. Source inventory is unchanged;
    every used byte gets source hash and local readback against its manifest.
    The verifier below accepts only paths assembled by this exact transfer.
    """
    admitted={}
    members={}
    for role,ref in TRAINED.items():
        name="policy-"+ref[7:]
        path=source/name
        manifest=checkpoint_inventory(path)
        if manifest["role"]!=role or digest(manifest)!=ref:
            raise PermissionError("retained checkpoint differs")
        model_files={k:v for k,v in manifest["files"].items() if k.startswith("model/")}
        if not model_files or "model/config.json" not in model_files:
            raise PermissionError("retained model payload missing")
        for k,v in model_files.items():
            safe_relative(k)
            members[name+"/"+k]=v
        members[name+"/manifest.json"]=hash_file(path/"manifest.json")
        admitted[name]=(manifest,model_files)
    if disk_usage(destination).free<sum(v["bytes"] for v in members.values())+2_000_000_000:
        raise RuntimeError("insufficient scratch for model-only staging")
    receipt=parallel_transfer(source,destination,members,deadline=deadline,
                              progress=lambda **row:print(json.dumps(row),flush=True))
    def verifier(path):
        path=Path(path)
        if path.parent!=destination or path.name not in admitted or path.resolve()!=path:
            raise PermissionError("unadmitted evaluation checkpoint")
        manifest,files=admitted[path.name]
        if json.loads((path/"manifest.json").read_bytes())!=manifest:
            raise PermissionError("local checkpoint manifest differs")
        actual={}
        for f in path.rglob("*"):
            if f.is_symlink():raise PermissionError("linked local checkpoint")
            if f.is_file() and f.name!="manifest.json":
                actual[f.relative_to(path).as_posix()]=f.stat().st_size
        if actual!={n:x["bytes"] for n,x in files.items()}:
            raise PermissionError("local model payload differs")
        return manifest
    return verifier,receipt

def open_runtime(root, deadline, *, lease_valid):
    if lease_valid() is not True or deadline.tzinfo is None or deadline<=datetime.now(timezone.utc):
        raise PermissionError("externally supervised lease required")
    if any(key in os.environ for key in ("RUNPOD_API_KEY","RUNPOD_S3_SECRET_ACCESS_KEY","RUNPOD_S3_ACCESS_KEY_ID","GITHUB_TOKEN","HF_TOKEN","ANVIL_POSTGRES_DSN")):
        raise PermissionError("control plane credentials in worker")
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    print('ANVIL_EVAL_STAGE=cuda_probe',flush=True)
    import torch
    if torch.__version__!="2.8.0+cu128" or torch.version.cuda!="12.8" or torch.cuda.device_count()!=1 or not torch.cuda.is_bf16_supported():
        raise PermissionError("pinned CUDA runtime differs")
    prop=torch.cuda.get_device_properties(0)
    if prop.name not in ("NVIDIA RTX PRO 6000 Blackwell Server Edition",) or prop.total_memory<90*1024**3 or (prop.major,prop.minor)!=(12,0):
        raise PermissionError("exact qualified GPU differs")
    root=Path(root)
    volume=GlobalVolumeConfig(GLOBAL)
    if not os.path.ismount(volume.mount_path) or root.resolve()!=root or root.is_relative_to(volume.mount_path) or root.stat().st_mode&0o077:
        raise PermissionError("private canonical worker root and Global mount required")
    if not os.statvfs(volume.mount_path).f_flag & os.ST_RDONLY:
        raise PermissionError("Global evaluation mount is not effectively read-only")
    print("ANVIL_EVAL_STAGE=mount_verified",flush=True)
    rb=(ROOT/"configs/models/hephaestus_role_model_stack_v1.json").read_bytes()
    plan=freeze(rb)
    stack,_=verified_original_roles(plan["registry_ref"])
    manifest=json.loads((ROOT/"configs/models/anvil_sequential_model_files.json").read_bytes())
    cache=root/"base-cache"
    print('ANVIL_EVAL_STAGE=base_stage',flush=True)
    stage=stage_cached_population(manifest,cache,volume=volume,deadline=deadline)
    weights=root/"weights";weights.mkdir(mode=0o700,exist_ok=False)
    print('ANVIL_EVAL_STAGE=trained_stage',flush=True)
    verifier,trained_stage=stage_trained(volume.mount_path/"anvil-ctde-population-exports-v1"/RECOVERY/"weights",weights,deadline)
    print('ANVIL_EVAL_STAGE=frozen_actor_setup',flush=True)
    specialists=SequentialSpecialists(registry_ref=plan["registry_ref"],
        adapter_source=global_role_archive_source(volume,stack),bucket=GLOBAL,adapter_cache=root/"adapters",
        hf_cache={r:cache for r in ROLES},checkpoint_root=weights,
        verify_snapshot=lambda r,s,p: (stage["source_sha256_verified_during_copy"] is True
            and stage["local_index_verified"] is True and manifest[r]["model_id"]==s.model_id
            and manifest[r]["revision"]==s.revision
            and p==cache/("models--"+s.model_id.replace("/","--"))/"snapshots"/s.revision),
        checkpoint_verifier=verifier)
    if specialists.initial!=plan["teams"]["original"]:
        raise PermissionError("original model identities differ")
    def load_frozen(identity,training):
        if training or lease_valid() is not True or datetime.now(timezone.utc)>=deadline:
            raise PermissionError("training or expired lease prohibited")
        actor=specialists(identity,False)
        if actor.model.training or any(p.requires_grad for p in actor.model.parameters()):
            raise PermissionError("actor not frozen")
        return actor
    runtime=SequentialRuntime(weights,load_actor=load_frozen,execution_ref=digest(plan),
        checkpoint_verifier=verifier)
    return runtime,{"base":stage,"trained":trained_stage,"plan_ref":digest(plan)}

def evaluate_first_pair(root, deadline, *, lease_valid, retain_row):
    """Minimum credible paired inference smoke. The durable sink is supplied by
    the authenticated controller; it must verify each content hash on readback.
    No implicit retries or further rows if the lease fails.
    """
    from anvil_posthoc_eval_20261226 import run_frozen
    rb=(ROOT/"configs/models/hephaestus_role_model_stack_v1.json").read_bytes()
    plan=freeze(rb)
    runtime,staging=open_runtime(root,deadline,lease_valid=lease_valid)
    def admit(case,arm):
        return lease_valid() is True and datetime.now(timezone.utc)<deadline
    def retain(row):
        return retain_row({"row_ref":digest(row),"row":row}) is True
    try:
        print('ANVIL_EVAL_STAGE=paired_rollout',flush=True)
        report=run_frozen(plan,rb,runtime.policy,admit,retain,maximum_rows=2)
        if report["complete"] or report["completed_rows"]!=2 or report["reports"]["trained"]["n"]!=1:
            raise PermissionError("unexpected minimum paired result")
        return {"staging":staging,"report":report,"scientific_claim":False,
                "promotion_authorized":False,"training_executed":False}
    finally:runtime.release()
