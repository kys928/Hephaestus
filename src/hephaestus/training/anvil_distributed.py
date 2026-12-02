"""FSDP2 per-specialist research runtime. Explicit torchrun ranks, no provisioning.

All ranks consume the same role-local observation/token stream. Different
specialists need not share weights or optimizers. The controller/critic stays
outside the actor's observation. CPU/Gloo tests qualify contracts, not NCCL.
"""
from datetime import timedelta
from pathlib import Path
from hashlib import sha256
import os,json
from hephaestus.schemas.anvil_ctde import digest,canonical

def init_group(*,cpu_fixture=False):
    import torch
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    world=int(os.environ["WORLD_SIZE"]); rank=int(os.environ["RANK"])
    local=int(os.environ["LOCAL_RANK"])
    if not 2<=world<=8 or not 0<=rank<world:
        raise ValueError("two to eight explicit distributed ranks required")
    if cpu_fixture:
        device=torch.device("cpu");backend="gloo"
    else:
        if not torch.cuda.is_available() or torch.cuda.device_count()!=world or local!=rank:
            raise RuntimeError("single-node exact multi-GPU roster required; no CPU fallback")
        torch.cuda.set_device(local)
        device=torch.device("cuda",local);backend="nccl"
        if not torch.cuda.is_bf16_supported():raise RuntimeError("BF16 CUDA required")
    dist.init_process_group(backend=backend,timeout=timedelta(seconds=180 if cpu_fixture else 900))
    mesh=init_device_mesh(device.type,(world,),mesh_dim_names=("role_shard",))
    return device,mesh

def transformer_layers(model):
    # Explicit model paths across the five admitted architectures. Refuse an
    # unknown layer layout; never silently shard the entire huge model as one unit.
    candidates=[]
    for path in ("model.layers","model.language_model.layers","language_model.model.layers",
                 "language_model.layers","transformer.h"):
        value=model
        for part in path.split("."):
            value=getattr(value,part,None)
        if value is not None and len(value):
            if all(value is not v for v in candidates):candidates.append(value)
    if len(candidates)!=1:raise ValueError("unknown or ambiguous transformer layer layout")
    return list(candidates[0])

def shard_model(model,mesh,*,layers=None,mixed=True,offload=False):
    import torch
    from torch.distributed.fsdp import fully_shard,MixedPrecisionPolicy,CPUOffloadPolicy
    if mesh.size()<2:raise ValueError("distributed sharding requires multiple ranks")
    if any(p.device.type!="cpu" for p in model.parameters()):
        raise ValueError("load one role on CPU before sharding; no replicated GPU staging")
    if layers is None:layers=transformer_layers(model)
    if not layers:raise ValueError("explicit nonempty layer partition required")
    kwargs={"mesh":mesh,"reshard_after_forward":True}
    if mixed:
        if mesh.device_type!="cuda":raise ValueError("BF16 qualification requires CUDA")
        kwargs["mp_policy"]=MixedPrecisionPolicy(param_dtype=torch.bfloat16,reduce_dtype=torch.float32)
    if offload:kwargs["offload_policy"]=CPUOffloadPolicy(pin_memory=True)
    for layer in layers:fully_shard(layer,**kwargs)
    fully_shard(model,**kwargs)
    return model

def consensus(value):
    import torch.distributed as dist
    values=[None]*dist.get_world_size()
    dist.all_gather_object(values,value)
    if any(v!=values[0] for v in values):
        raise RuntimeError("distributed role control or identity diverged")
    return values[0]

def choose_token(lp,generator):
    """Only rank zero samples; every rank advances the identical token."""
    import torch
    import torch.distributed as dist
    token=torch.empty((1,),device=lp.device,dtype=torch.long)
    if dist.get_rank()==0:token.copy_(torch.multinomial(lp.exp(),1,generator=generator))
    dist.broadcast(token,src=0)
    return int(token.item())

def local_stats(model):
    import torch
    from torch.distributed.tensor import DTensor
    logical=local=0;h=sha256();finite=True
    for name,p in model.named_parameters():
        if not p.requires_grad:continue
        if not isinstance(p,DTensor):raise RuntimeError("trainable parameter is not sharded")
        t=p.to_local().detach().contiguous()
        logical+=p.numel();local+=t.numel()
        finite=finite and bool(torch.isfinite(t).all())
        h.update(name.encode());h.update(str(tuple(t.shape)).encode())
        h.update(t.cpu().view(torch.uint8).numpy().tobytes())
    return {"logical_trainable":logical,"local_trainable":local,"finite":finite,"local_sha256":h.hexdigest()}

def gathered_stats(model):
    import torch.distributed as dist
    rows=[None]*dist.get_world_size()
    dist.all_gather_object(rows,local_stats(model))
    if (not all(x["finite"] and x["logical_trainable"]==rows[0]["logical_trainable"] for x in rows)
            or sum(x["local_trainable"] for x in rows)!=rows[0]["logical_trainable"]
            or not all(0<x["local_trainable"]<x["logical_trainable"] for x in rows)):
        raise RuntimeError("parameter shard coverage or finite-state check failed")
    return rows

def save_sharded(root,model,optimizer,*,identity,receipt):
    """Collective checkpoint; every rank writes state and RNG before publication.
    The caller retains the independently rehashed manifest outside this Pod.
    """
    import torch
    import torch.distributed as dist
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_state_dict
    rank=dist.get_rank()
    consensus({"identity":identity,"receipt":receipt})
    root=Path(root)
    if rank==0:root.mkdir(parents=True,exist_ok=False)
    dist.barrier()
    ms,osd=get_state_dict(model,optimizer)
    dcp.save({"model":ms,"optimizer":osd},checkpoint_id=root/"dcp")
    rng={"cpu":torch.random.get_rng_state()}
    if dist.get_backend()=="nccl":rng["cuda"]=torch.cuda.get_rng_state()
    torch.save(rng,root/f"rng-{rank}.pt")
    dist.barrier()
    if rank==0:
        files={}
        for path in sorted(root.rglob("*")):
            if path.is_symlink():raise PermissionError("checkpoint contains link")
            if path.is_file():
                h=sha256()
                with path.open("rb") as f:
                    for part in iter(lambda:f.read(8<<20),b""):h.update(part)
                    os.fsync(f.fileno())
                files[path.relative_to(root).as_posix()]={"bytes":path.stat().st_size,"sha256":h.hexdigest()}
        manifest={"schema":"anvil.ctde-sharded-checkpoint.v1","identity":identity,
                  "world_size":dist.get_world_size(),"receipt":receipt,"files":files}
        with (root/"manifest.json").open("xb") as f:
            f.write(canonical(manifest));f.flush();os.fsync(f.fileno())
    dist.barrier()
    return verify_sharded(root)

def verify_sharded(root):
    root=Path(root)
    manifest=json.loads((root/"manifest.json").read_bytes())
    if manifest.get("schema")!="anvil.ctde-sharded-checkpoint.v1":raise ValueError("checkpoint schema differs")
    files={}
    for path in root.rglob("*"):
        if path.is_symlink():raise PermissionError("checkpoint contains link")
        if path.is_file() and path.name!="manifest.json":
            h=sha256()
            with path.open("rb") as f:
                for part in iter(lambda:f.read(8<<20),b""):h.update(part)
            files[path.relative_to(root).as_posix()]={"bytes":path.stat().st_size,"sha256":h.hexdigest()}
    if files!=manifest["files"]:raise ValueError("distributed checkpoint bytes differ")
    return digest(manifest)

def restore_sharded(root,model,optimizer,*,expected_ref,identity):
    import torch
    import torch.distributed as dist
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_state_dict,set_state_dict
    root=Path(root)
    if consensus(verify_sharded(root))!=expected_ref:raise ValueError("checkpoint commitment differs")
    manifest=json.loads((root/"manifest.json").read_bytes())
    if manifest["identity"]!=identity or manifest["world_size"]!=dist.get_world_size():
        raise PermissionError("checkpoint role or rank roster differs")
    ms,osd=get_state_dict(model,optimizer)
    payload={"model":ms,"optimizer":osd}
    dcp.load(payload,checkpoint_id=root/"dcp")
    set_state_dict(model,optimizer,model_state_dict=payload["model"],optim_state_dict=payload["optimizer"])
    rng=torch.load(root/f"rng-{dist.get_rank()}.pt",weights_only=True,map_location="cpu")
    torch.random.set_rng_state(rng["cpu"])
    if dist.get_backend()=="nccl":torch.cuda.set_rng_state(rng["cuda"])
    dist.barrier()

def optimize_sharded(actor,optimizer,records,replay_rows,*,replay_admission):
    """Run the actual cooperative+SFT+KL objective collectively, then verify shards."""
    import torch.distributed as dist
    from hephaestus.training.anvil_ctde import optimize_role
    from dataclasses import asdict
    consensus(digest({"role":actor.identity.role,"checkpoint":actor.identity.checkpoint_ref,
                      "records":[[asdict(t),a] for t,a in records],"replay":replay_rows}))
    before=gathered_stats(actor.model)
    receipt=optimize_role(actor,optimizer,records,replay_rows,replay_admission=replay_admission)
    after=gathered_stats(actor.model)
    if not any(a["local_sha256"]!=b["local_sha256"] for a,b in zip(before,after)):
        raise RuntimeError("optimizer did not change any actual trainable shard")
    # Keep numeric results from each rank, not a fictional consensus about
    # bit-identical floating-point execution.
    receipts=[None]*dist.get_world_size()
    dist.all_gather_object(receipts,receipt)
    return {"schema":"anvil.ctde-sharded-update.v1","role":actor.identity.role,
            "old_policy_ref":actor.identity.checkpoint_ref,"world_size":dist.get_world_size(),
            "before":before,"after":after,"rank_receipts":receipts,
            "actual_optimizer_updates":1,"production_promotion_authorized":False}
