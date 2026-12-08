"""Disposable real-model FSDP2 qualification. Not scientific CTDE training."""
from dataclasses import asdict,replace
from hashlib import sha256
import gc,json,os,re,sys,traceback,math,time
from datetime import datetime,timezone
from anvil_ctde_cache_preflight import publish,await_preflight,validate_preflight
from pathlib import Path
from shutil import disk_usage,rmtree
from copy import deepcopy
import torch
import torch.distributed as dist
from hephaestus.training.anvil_distributed import (init_group,shard_model,choose_token,consensus,
    optimize_sharded,save_sharded,restore_sharded,gathered_stats)
from hephaestus.llm.anvil_ctde_actor import HFCooperativeActor
from hephaestus.schemas.anvil_ctde import PolicyIdentity,digest
from hephaestus.training.anvil_ctde import Transition
from hephaestus.training.anvil_role_replay import OriginalRoleReplay
from hephaestus.production.original_cuda_identity import verified_original_roles,registry_digest
from hephaestus.providers.runpod.global_volume import GlobalVolumeConfig,global_role_archive_source
from hephaestus.llm.certified_runtime import VerifiedRoleAdapters
from anvil_stage_priority_models import MANIFEST_REF,run as verify_base,open_regular,check_stream,validate_offline_index
from hephaestus.providers.runpod.anvil_hardware import GPU_NAMES,MIN_BYTES
from hephaestus.providers.runpod.anvil_ctde_lease import hardware_policy,GPU_COUNT,SUPPORTED_COMPUTE_CAPABILITIES
from anvil_live_pod_gateway import report_worker_error

ROOT=Path(__file__).resolve().parents[1]
GLOBAL="cmw51pjsk000007l9a0mv1jga"
DIAG_REPLAY="sha256:5bf7ffd6a3fb234066ba69921d47c8873e82131daf08776f896ed79a64eca7ef"
def stage(name):
    if int(os.environ["RANK"])==0:print("ANVIL_WORKER_STAGE="+name,flush=True)

def load_role(spec,adapter,cache,*,full):
    from transformers import Mistral3ForConditionalGeneration,MistralCommonBackend
    snap=cache/("models--"+spec.model_id.replace("/","--"))/"snapshots"/spec.revision
    if snap.resolve(strict=True)!=snap:raise PermissionError("offline cache differs")
    from peft import PeftModel
    base=Mistral3ForConditionalGeneration.from_pretrained(snap,local_files_only=True,
        trust_remote_code=False,dtype=torch.float32 if full else torch.bfloat16)
    model=PeftModel.from_pretrained(base,str(adapter),is_trainable=False,local_files_only=True).merge_and_unload()
    model.requires_grad_(False)
    if full:
        for name,param in model.named_parameters():
            param.requires_grad_("vision_tower" not in name and "multi_modal_projector" not in name)
    model.eval()
    return model,MistralCommonBackend.from_pretrained(snap)

def qualification_observation(role):
    # Role-local fixture observation; not a claimed team trajectory.
    return {"role":role,"objective":"Inspect the reported data and propose the most useful read-only action.",
         "phase":"discussion","turn":1,"remaining_turns":12,"remaining_tokens":1024,
         "remaining_experiments":2,"reported_metrics":{"reported_nll":2.4,"reported_accuracy":.18},
         "visible_evidence":{"tokenizer_audit":{"roundtrip_sample_agreement":0.0}},
         "public_history":[],"pending_intervention":None,"declared_causes":[],
         "allowed_options":["pass","hypothesis:tokenizer_mismatch","request:data_audit"] if role=="diagnosis" else ["pass","propose:align_tokenizer","request:data_audit"]}

def sample_record(actor,role):
    obs=qualification_observation(role)
    stage(role+"_rollout")
    sample=actor.sample(obs,271828,max_tokens=192)
    stage(role+"_consensus")
    consensus(digest({"prompt":sample.prompt_ids,"generation":sample.generated_ids,"action":sample.action,
                      "finish":sample.finish,"policy_ref":sample.policy_ref,"grammar_ref":sample.grammar_ref}))
    # Rank zero actually selects the tokens. Its original sampling probability
    # is the immutable behavior-policy score, not a local recomputation.
    scores=[None]*dist.get_world_size()
    dist.all_gather_object(scores,float(sample.old_logprob))
    if not all(math.isfinite(x) for x in scores):raise FloatingPointError("nonfinite rollout likelihood")
    sample=replace(sample,old_logprob=scores[0])
    tolerance=max(.1,.002*sample.tokens)
    stage(role+"_likelihood")
    comparisons={}
    for mode in ("full_sequence","matched_cached"):
        actor.likelihood_execution=mode
        with torch.no_grad():lp=actor.logprob(obs,sample)
        error=abs(float(lp.detach())-sample.old_logprob)
        del lp
        errors=[None]*dist.get_world_size()
        dist.all_gather_object(errors,error if math.isfinite(error) else None)
        comparisons[mode]=errors
        # Identical branch on every rank. Preserve the true rollout score,
        # exact masks, original tolerance and all rank observations.
        if all(x is not None and x<=tolerance for x in errors):break
    else:
        error=next((x for x in comparisons["matched_cached"] if x is None or x>tolerance))
        print("ANVIL_LIKELIHOOD_MISMATCH="+json.dumps({"role":role,"tokens":sample.tokens,"error":error,"tolerance":tolerance},separators=(",",":")),file=sys.stderr,flush=True)
        raise ValueError("masked likelihood replay differs")
    comparison={"role":role,"tokens":sample.tokens,"tolerance":tolerance,
                "likelihood_execution":actor.likelihood_execution,"rank_absolute_errors":comparisons,
                "rank_rollout_absolute_differences":[abs(x-scores[0]) for x in scores]}
    if dist.get_rank()==0:
        print("ANVIL_LIKELIHOOD_COMPARISON="+json.dumps(comparison,sort_keys=True),flush=True)
        root=Path("/tmp/ctde-gpu-qualification")
        evidence_path=root/(role+"-sampling.json")
        with evidence_path.open("x") as stream:json.dump(comparison,stream,sort_keys=True)
    return obs,sample,{"sample":asdict(sample),"likelihood_absolute_error":max(comparisons[actor.likelihood_execution]),
                       "likelihood_comparison":comparison,"real_cuda":True}

def verify_acquired_cache(volume,progress=lambda _:None):
    """Fresh-mount readback of the three exact bases, without writing or downloading."""
    manifest=json.loads((ROOT/"configs/models/anvil_sequential_model_files.json").read_bytes())
    ref=digest(manifest)
    if ref!="sha256:8733d63099a9922863416cf50ad612cc3c3fcafd63404dc8c931f4cf92a63885":
        raise PermissionError("five-role manifest differs")
    prefix=volume.mount_path/"anvil-base-models-v1-8733d63099a99228"
    receipt=(prefix/"CACHE_READY.json").read_bytes()
    if sha256(receipt).hexdigest()!="88e04d9ca49a851424ac92b310a5630d53dff06d42889119b59222b292dcd504":
        raise PermissionError("acquisition receipt differs")
    files=total=0
    for role in ("controller","evaluator","judge"):
        started=time.monotonic()
        entry=manifest[role]
        snapshot=prefix/("models--"+entry["model_id"].replace("/","--"))/"snapshots"/entry["revision"]
        if snapshot.resolve(strict=True)!=snapshot:
            raise PermissionError("acquired snapshot is not canonical")
        for name,item in sorted(entry["files"].items()):
            if Path(name).name!=name:raise ValueError("invalid pinned member")
            with open_regular(snapshot/name,item["bytes"]) as stream:check_stream(stream,item)
            files+=1;total+=item["bytes"]
        validate_offline_index(snapshot,entry["files"])
        stage("acquired_"+role+"_verified")
        progress({"role":role,"files":len(entry["files"]),"bytes":sum(v["bytes"] for v in entry["files"].values()),"seconds":round(time.monotonic()-started,3)})
    if files!=34 or total!=32101346632:raise ValueError("acquired cache scope differs")
    return {"manifest_ref":ref,"files":files,"bytes":total,"all_sha256_verified":True,"index_verified":True,
            "receipt_sha256":sha256(receipt).hexdigest()}

def main():
    if any(key in os.environ for key in ("RUNPOD_API_KEY","RUNPOD_S3_SECRET_ACCESS_KEY","RUNPOD_S3_ACCESS_KEY_ID","GITHUB_TOKEN","HF_TOKEN","ANVIL_POSTGRES_DSN")):
        raise PermissionError("worker received control-plane credentials")
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    if torch.__version__!="2.8.0+cu128" or torch.version.cuda!="12.8":raise RuntimeError("pinned CUDA Torch differs")
    torch.set_num_threads(2)
    torch.manual_seed(271828)
    pod=os.environ["RUNPOD_POD_ID"]
    if not re.fullmatch(r"[A-Za-z0-9]{4,40}",pod):raise ValueError("exact Pod identity absent")
    rank=int(os.environ["RANK"])
    if int(os.environ["WORLD_SIZE"])!=GPU_COUNT:raise ValueError("exact two CUDA ranks required")
    volume=GlobalVolumeConfig(GLOBAL)
    if not os.path.ismount(volume.mount_path):raise PermissionError("Global mount absent")
    cache=volume.mount_path/("anvil-priority-models-v1-"+MANIFEST_REF[:16])
    root=Path("/tmp/ctde-gpu-qualification")
    deadline=datetime.fromisoformat(os.environ["ANVIL_DEADLINE_UTC"])
    # The entire checksum preflight precedes NCCL initialization. A slow
    # filesystem must not consume an idle peer's collective timeout.
    if rank==0:
        root.mkdir(mode=0o700,exist_ok=False)
        if disk_usage(root).free<60*1024**3:raise RuntimeError("checkpoint scratch disk insufficient")
        started=time.monotonic()
        progress={"schema":"anvil.ctde-cache-progress.v1","pod_id":pod,"priority_verified":False,"roles":[]}
        def record(row):
            progress["roles"].append(row)
            publish(root/"cache-progress.json",progress)
        publish(root/"cache-progress.json",progress)
        stage("model_manifest")
        verify_base(cache,planner_blobs=None)
        progress.update(priority_verified=True,priority_seconds=round(time.monotonic()-started,3))
        publish(root/"cache-progress.json",progress)
        stage("acquired_cache_readback")
        acquired=verify_acquired_cache(volume,record)
        publish(root/"cache-preflight.json",{"schema":"anvil.ctde-cache-preflight.v1","pod_id":pod,
            "priority_manifest_sha256":MANIFEST_REF,"priority_verified":True,"acquired_cache":acquired,
            "seconds":round(time.monotonic()-started,3)})
    preflight=await_preflight(root/"cache-preflight.json",pod=pod,priority_ref=MANIFEST_REF,deadline=deadline)
    acquired=[preflight["acquired_cache"]]
    stage("cache_preflight_verified")
    device,mesh=init_group()
    try:
        if dist.get_world_size()!=GPU_COUNT:raise ValueError("exact two CUDA ranks required")
        sku=os.environ["ANVIL_GPU_SKU"]
        policy=hardware_policy()
        if (sku not in policy["allowed_skus"] or torch.cuda.get_device_name(device) not in GPU_NAMES[sku]
            or torch.cuda.get_device_properties(device).total_memory<policy["min_actual_vram_bytes"]
            or tuple(torch.cuda.get_device_capability(device)) not in SUPPORTED_COMPUTE_CAPABILITIES
            or not torch.cuda.is_bf16_supported()):
            raise RuntimeError("GPU capability or identity differs")
        hardware={"rank":dist.get_rank(),"device":torch.cuda.get_device_name(device),
                  "vram_bytes":torch.cuda.get_device_properties(device).total_memory,
                  "compute_capability":list(torch.cuda.get_device_capability(device)),"bf16":True}
        roster=[None]*GPU_COUNT
        dist.all_gather_object(roster,hardware)
        if len({(r["device"],tuple(r["compute_capability"]),r["vram_bytes"]) for r in roster})!=1:
            raise RuntimeError("homogeneous GPU roster required")
        x=torch.tensor([dist.get_rank()+1.],device=device)
        dist.all_reduce(x)
        if x.item()!=3.:raise RuntimeError("NCCL collective failed")
        consensus(digest(preflight))
        if rank==0:
            publish(root/"startup-evidence.json",{"schema":"anvil.ctde-distributed-startup.v1","pod_id":pod,
                "backend":dist.get_backend(),"world_size":dist.get_world_size(),"collective_sum":x.item(),
                "gpu_sku":sku,"hardware_policy_ref":digest(policy),"gpu_roster":roster,"acquired_cache":acquired[0],
                "cache_preflight_seconds":preflight["seconds"]})
        stack,contract=verified_original_roles(registry_digest())
        adapters=VerifiedRoleAdapters(global_role_archive_source(volume,stack),GLOBAL,root/"adapters")
        receipts=[]
        for role in ("diagnosis","planner"):
            stage(role+"_load")
            spec=stack.resolve(role)
            adapter=adapters.materialize(spec)
            model,tok=load_role(spec,adapter,cache,full=role=="diagnosis")
            teacher=None
            if role=="diagnosis":
                # Separate frozen reference from identical certified source,
                # not the updated student or a reference derived after training.
                teacher,_=load_role(spec,adapter,cache,full=False)
                teacher=shard_model(teacher,mesh,mixed=False)
            model=shard_model(model,mesh,mixed=role=="diagnosis")
            identity=PolicyIdentity(role,digest({"model_id":spec.model_id,"base_revision":spec.revision,
                    "adapter_sha256":spec.adapter.sha256,"qualification_copy":True,"likelihood_policy":"full_then_matched_cached_same_rollout_v1","mode":"full" if role=="diagnosis" else "frozen"}))
            actor=HFCooperativeActor(model,tok,identity,load_kind="mistral3",reference=teacher,
                 execution_device=device,reference_device=device,token_selector=choose_token)
            torch.cuda.reset_peak_memory_stats(device)
            stage(role+"_sample")
            if role=="planner":
                with torch.no_grad():obs,sample,rec=sample_record(actor,role)
            else:obs,sample,rec=sample_record(actor,role)
            receipt={"role":role,"model_id":spec.model_id,"revision":spec.revision,"adapter_sha256":spec.adapter.sha256,
                     "model_manifest_sha256":MANIFEST_REF,"generation":rec,"full_weight_update":False}
            if role=="diagnosis":
                stage("diagnosis_optimizer")
                replay=OriginalRoleReplay(ROOT,role,contract,tok)
                if replay.manifest_ref!=DIAG_REPLAY:raise ValueError("actual replay differs from qualified exact prompt source")
                rows=replay.sample(1,271828)
                optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-6,foreach=False)
                t=Transition({},obs,role,sample,[0.])
                update=optimize_sharded(actor,optimizer,[(t,.25)],rows,replay_admission=replay.admits)
                stage("diagnosis_checkpoint")
                checkpoint=root/"diagnosis-dcp"
                ref=save_sharded(checkpoint,model,optimizer,identity=asdict(identity),receipt=update)
                after=gathered_stats(model)
                # Reopen the real sharded checkpoint after deliberately
                # changing a private copy's shard; never modify certified source.
                from torch.distributed.tensor import DTensor
                with torch.no_grad():
                    first=next(p for p in model.parameters() if p.requires_grad and isinstance(p,DTensor))
                    first.to_local().add_(1.)
                if gathered_stats(model)==after:raise RuntimeError("restore challenge did not alter model")
                restore_sharded(checkpoint,model,optimizer,expected_ref=ref,identity=asdict(identity))
                if gathered_stats(model)!=after:raise RuntimeError("actual restored weight shards differ")
                receipt.update(full_weight_update=True,optimizer=update,replay_manifest_ref=replay.manifest_ref,
                               sharded_checkpoint_ref=ref,checkpoint_restore_verified=True,
                               checkpoint_manifest=json.loads((checkpoint/"manifest.json").read_bytes()),
                               fixture_advantage_not_scientific_reward=True)
                dist.barrier()
                if dist.get_rank()==0:rmtree(checkpoint)
                dist.barrier()
                del optimizer,replay,first
            memory=[None]*2
            dist.all_gather_object(memory,{"rank":dist.get_rank(),"device":torch.cuda.get_device_name(device),
                "vram_bytes":torch.cuda.get_device_properties(device).total_memory,
                "peak_allocated_bytes":torch.cuda.max_memory_allocated(device)})
            receipt["rank_memory"]=memory
            if dist.get_rank()==0:
                receipts.append(receipt)
                progress=root/"progress.tmp"
                progress.write_text(json.dumps({"roles":receipts,"pod_id":pod},sort_keys=True))
                os.replace(progress,root/"progress.json")
                print("CTDE_REAL_ROLE_RECEIPT="+json.dumps(receipt,sort_keys=True),flush=True)
            del actor,model,teacher,tok
            gc.collect();torch.cuda.empty_cache();dist.barrier()
        if dist.get_rank()==0:print("CTDE_REAL_GPU_RESULT="+json.dumps({"schema":"anvil.ctde-real-gpu-qualification.v1",
            "pod_id":pod,"backend":dist.get_backend(),"world_size":2,"torch":torch.__version__,"cuda":torch.version.cuda,
            "gpu_sku":sku,"hardware_policy_ref":digest(policy),"gpu_roster":roster,
            "roles":receipts,"acquired_cache":acquired[0],"original_specialist_weights_loaded":True,"scientific_collective_learning":False,
            "production_promotion_authorized":False,"ephemeral_checkpoint_removed":True},sort_keys=True),flush=True)
    finally:dist.destroy_process_group()
if __name__=="__main__":
    try:main()
    except Exception as e:
        report_worker_error(e)
        for frame in traceback.extract_tb(e.__traceback__)[-12:]:
            name=Path(frame.filename).name
            if re.fullmatch(r"[A-Za-z0-9_]{1,80}\.py",name) and re.fullmatch(r"[A-Za-z0-9_<>]{1,80}",frame.name):
                print(f"ANVIL_WORKER_FRAME={name}:{frame.lineno}:{frame.name}",file=sys.stderr,flush=True)
        sys.exit(1)
