"""Run a bounded real sequential campaign on an already-authorized Pod.

This entry point never allocates hardware, reads protected evaluation material,
or promotes weights. A separate controller must authorize and enforce lease,
retain compact evidence, and clean up the exact owned Pod.
"""
import argparse,json,os,re,time,sys,traceback
from pathlib import Path
from datetime import datetime,timezone,timedelta
from hephaestus.schemas.anvil_ctde import ROLES,digest
from hephaestus.production.original_cuda_identity import verified_original_roles,registry_digest
from hephaestus.providers.runpod.global_volume import GlobalVolumeConfig,global_role_archive_source
from hephaestus.production.anvil_ctde_sequential import SequentialSpecialists
from hephaestus.training.anvil_sequential import SequentialRuntime,TRAINING_RUNTIME_REF
from hephaestus.training.anvil_ctde_checkpoint import PrivateCheckpointVerifier
from hephaestus.training.anvil_ctde_sequential_campaign import SequentialCTDECampaign
from hephaestus.training.anvil_ctde_opportunity_campaign import OpportunitySequentialCampaign
from hephaestus.research.anvil_role_opportunity import OPPORTUNITY_REF
from hephaestus.training.anvil_ctde_campaign import CTDEPlan
from hephaestus.training.anvil_ctde import CentralCritic
from hephaestus.training.anvil_role_replay import OriginalRoleReplay
from hephaestus.research.anvil_curriculum import AdaptiveCurriculum
from hephaestus.research.anvil_scenarios import generate
from hephaestus.training.anvil_sandbox import NeuralSandbox
from hephaestus.control.anvil_cooperative import CooperativeEpisode
from hephaestus.state.anvil_ctde import CooperativeJournal
from hephaestus.storage.filesystem import FileSystemArtifactStore
from hephaestus.storage.sqlite import SQLiteStateRepository
from anvil_ctde_sequential_models import require_scratch
from anvil_ctde_sequential_stage import stage_cached_population
from anvil_ctde_sequential_evidence import evidence,RETENTION,retained_scope,validate_export_receipt
from anvil_ctde_sequential_export import export_population
from anvil_live_pod_gateway import telemetry_emit
from hephaestus.llm.anvil_ctde_prompt_date import freeze_sequential_template,EVALUATOR_REPLAY_DATE

ROOT=Path(__file__).resolve().parents[1]
GLOBAL="cmw51pjsk000007l9a0mv1jga"
SKU="NVIDIA RTX PRO 6000 Blackwell Server Edition"

def report_stage(stage):
    print("ANVIL_WORKER_STAGE="+stage,flush=True)
    telemetry_emit("stage",rank=0,stage=stage)

def report_progress(role,phase,done,total,manual):
    telemetry_emit("progress",rank=0,stage=role+"_"+phase,done=done,total=total)
    if manual and phase.startswith("optimizer"):
        print(f"ANVIL_TRAINING_PROGRESS={role}:{phase}:{done}/{total}",flush=True)

def admit_replay(role,snapshot,contract,expected):
    from transformers import AutoTokenizer,MistralCommonBackend
    report_stage("replay_"+role+"_tokenizer")
    tok=(MistralCommonBackend.from_pretrained(snapshot) if contract.profile(role)["load_kind"]=="mistral3"
         else AutoTokenizer.from_pretrained(snapshot,local_files_only=True,trust_remote_code=False))
    tok=freeze_sequential_template(role,tok)
    report_stage("replay_"+role+"_rows")
    replay=OriginalRoleReplay(ROOT,role,contract,tok)
    report_stage("replay_"+role+"_manifest")
    if replay.manifest_ref!=expected:
        print("ANVIL_REPLAY_MISMATCH="+role+":"+expected+":"+replay.manifest_ref,file=sys.stderr,flush=True)
        raise PermissionError("role replay differs")
    print("CTDE_SEQUENTIAL_ADMITTED="+role,flush=True)
    return replay

def run(plan,expected_ref,root,*,manual_operator=False):
    report_stage("cuda_probe")
    import torch
    if digest(plan)!=expected_ref or plan["schema"]!="anvil.ctde-sequential-worker.v1" or plan.get("training_runtime_ref")!=TRAINING_RUNTIME_REF:
        raise PermissionError("worker plan commitment differs")
    if any(key in os.environ for key in ("RUNPOD_API_KEY","RUNPOD_S3_SECRET_ACCESS_KEY","RUNPOD_S3_ACCESS_KEY_ID","GITHUB_TOKEN","HF_TOKEN","ANVIL_POSTGRES_DSN")):
        raise PermissionError("worker received control-plane credentials")
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    if (torch.__version__!="2.8.0+cu128" or torch.version.cuda!="12.8"
            or torch.cuda.device_count()!=1 or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("pinned single CUDA environment differs")
    # Host RAM is required for FP32 CPU AdamW moments and model loading.
    meminfo=Path("/proc/meminfo").read_text().splitlines()
    host_bytes=int(next(x.split()[1] for x in meminfo if x.startswith("MemTotal:")))*1024
    cgroup=Path("/sys/fs/cgroup/memory.max")
    if cgroup.is_file() and cgroup.read_text().strip()!="max":host_bytes=min(host_bytes,int(cgroup.read_text().strip()))
    if not manual_operator and host_bytes<128*1024**3:raise RuntimeError("insufficient host RAM for offloaded optimizer")
    prop=torch.cuda.get_device_properties(0)
    if (plan["sku"]!=SKU or prop.name not in (SKU,"NVIDIA RTX PRO 6000 Blackwell Server Edition")
            or prop.total_memory<90*1024**3 or (prop.major,prop.minor)!=(12,0)):
        raise PermissionError("exact 96 GB Blackwell GPU required")
    if plan["pod_id"]!=os.environ.get("RUNPOD_POD_ID") or not re.fullmatch(r"[A-Za-z0-9]{4,40}",plan["pod_id"]):
        raise PermissionError("Pod identity differs")
    if manual_operator != (plan.get("manual_operator") is True):
        raise PermissionError("manual execution mode differs")
    if not manual_operator and plan.get("deadline") is None:
        raise PermissionError("automated worker requires deadline")
    deadline=datetime.fromisoformat(plan["deadline"]) if plan.get("deadline") else None
    if deadline is not None and (deadline.tzinfo is None or deadline<=datetime.now(timezone.utc)):
        raise PermissionError("worker lease expired")
    protocol=json.loads((ROOT/"configs/research/anvil_ctde_acceptance.json").read_bytes())
    seeds=protocol["training_seeds"]
    campaign=CTDEPlan(**plan["campaign"])
    opportunity=plan.get("opportunity_protocol_ref")
    if "opportunity_protocol_ref" in plan and opportunity!=OPPORTUNITY_REF:
        raise PermissionError("unqualified opportunity protocol")
    if campaign.seed not in seeds or plan["protocol_ref"]!=digest(protocol):
        raise PermissionError("frozen campaign seed or protocol differs")
    retained=plan.get("retention")!=RETENTION
    retention=retained_scope(plan) if retained else RETENTION
    if opportunity and (not retained or campaign.episodes_per_role!=1 or campaign.epochs!=1):
        raise PermissionError("opportunity campaign requires exact retained one-round scope")
    training_deadline=(deadline-timedelta(seconds=retention["export_reserve_seconds"]+retention["review_seconds"])
        if retained and not manual_operator else deadline)
    def authorize(ref,phase):
        return ref==campaign.ref and (training_deadline is None or datetime.now(timezone.utc)<training_deadline)
    if plan["registry_ref"]!=registry_digest():raise PermissionError("registry differs")
    manifest=json.loads((ROOT/"configs/models/anvil_sequential_model_files.json").read_bytes())
    if digest(manifest)!=plan["model_manifest_ref"]:raise PermissionError("model manifest differs")
    from anvil_ctde_training_memory import memory_plan,admit_memory
    memory=memory_plan(manifest,bounded_optimizer=manual_operator)
    if manual_operator:
        from hephaestus.training.anvil_bounded_adamw import PROFILE_REF,host_memory
        if plan.get("optimizer_profile_ref")!=PROFILE_REF:raise PermissionError("manual optimizer profile differs")
        host_bytes,available=host_memory()
    observed=admit_memory(memory,host_bytes,torch.cuda.mem_get_info()[0])
    if manual_operator:observed["available_host_bytes"]=available
    print("ANVIL_TRAINING_MEMORY_PREFLIGHT="+json.dumps({"estimate":memory,"observed":observed},sort_keys=True),flush=True)
    if root.resolve()!=root or not root.is_dir() or root.stat().st_mode&0o077:
        raise PermissionError("private canonical worker root required")
    volume=GlobalVolumeConfig(GLOBAL)
    if not os.path.ismount(volume.mount_path) or root.is_relative_to(volume.mount_path):
        raise PermissionError("source mount absent or scratch overlaps source")
    # All five original models now exist on Global. Stage once to local disk.
    if campaign.epochs!=1:raise PermissionError("only one round admitted by this worker export contract")
    from shutil import disk_usage
    from anvil_ctde_sequential_models import checkpoint_budget
    if disk_usage(root).free<checkpoint_budget(manifest,1)+57_704_195_176:
        raise RuntimeError("local scratch insufficient for staging plus checkpoint")
    if "export" in plan or training_deadline is not None and datetime.now(timezone.utc)>=training_deadline:
        raise PermissionError("invalid export scope or insufficient training window")
    recovery=None;recover_only=False;sealed_salvage={}
    if manual_operator:
        from hephaestus.state.anvil_manual_recovery import RecoveryRecords,LEGACY_ID,PERSISTED_JUDGE_REF,PERSISTED_DIAGNOSIS_REF,SEALED_PLANNER_REF
        activation=os.environ["ANVIL_LIVE_ACTIVATION"]
        if not re.fullmatch(r"[a-f0-9]{40}",activation) or not retained or not opportunity:
            raise PermissionError("manual retained recovery scope differs")
        recovery=RecoveryRecords(volume.mount_path/"anvil-recovery"/activation,plan,resume=plan.get("resume") is True)
        if activation==LEGACY_ID:
            recovery.require_role_checkpoint("judge",PERSISTED_JUDGE_REF)
            recovery.require_role_checkpoint("diagnosis",PERSISTED_DIAGNOSIS_REF)
            sealed_salvage={"planner":SEALED_PLANNER_REF}
            recover_only=True
            print("ANVIL_PERSISTED_JUDGE_REQUIRED="+PERSISTED_JUDGE_REF,flush=True)
    report_stage("model_staging")
    local_cache=root/"base-cache"
    stage=stage_cached_population(manifest,local_cache,volume=volume,deadline=training_deadline,
        progress=lambda **row:telemetry_emit("cache",rank=0,stage="model_staging",**row))
    print("CTDE_SEQUENTIAL_STAGE="+json.dumps(stage),flush=True)
    storage=require_scratch(root,manifest,campaign.epochs)
    print("CTDE_SEQUENTIAL_STORAGE="+json.dumps(storage),flush=True)
    report_stage("model_manifest")
    roots={r:local_cache for r in ROLES}
    if any(p.resolve(strict=True)!=p for p in roots.values()):
        raise PermissionError("canonical cache roots required")
    specs=[s for s in generate() if s.split=="train"]
    if digest([s.identity for s in specs])!=plan["train_scenarios_ref"]:
        raise PermissionError("training corpus differs")
    stack,contract=verified_original_roles(plan["registry_ref"])
    (root/"weights").mkdir(mode=0o700,exist_ok=False)
    checkpoint_verifier=PrivateCheckpointVerifier(root/"weights")
    specialists=SequentialSpecialists(registry_ref=plan["registry_ref"],
        adapter_source=global_role_archive_source(volume,stack),bucket=GLOBAL,
        adapter_cache=root/"adapters",hf_cache=roots,checkpoint_root=root/"weights",
        verify_snapshot=lambda r,s,p: (stage["source_sha256_verified_during_copy"] is True
            and stage["local_index_verified"] is True and manifest[r]["model_id"]==s.model_id
            and manifest[r]["revision"]==s.revision
            and p==local_cache/("models--"+s.model_id.replace("/","--"))/"snapshots"/s.revision),
        checkpoint_verifier=checkpoint_verifier,
        progress=lambda role,phase,done,total: report_progress(role,phase,done,total,manual_operator))
    replay={r:admit_replay(r,specialists.snapshots[r],contract,plan["replay_refs"][r]) for r in ROLES}
    torch.manual_seed(campaign.seed)
    torch.set_num_threads(2)
    execution_binding={**{k:plan[k] for k in ("schema","sku","campaign","protocol_ref","registry_ref","model_manifest_ref","train_scenarios_ref","replay_refs")},
                          "evaluator_prompt_date":EVALUATOR_REPLAY_DATE,"training_runtime_ref":TRAINING_RUNTIME_REF}
    if opportunity:execution_binding["opportunity_protocol_ref"]=opportunity
    execution_ref=digest(execution_binding)
    runtime_type=SequentialRuntime;runtime_options={}
    if manual_operator:
        from hephaestus.training.anvil_manual_runtime import ManualSequentialRuntime
        from anvil_ctde_manual_persistence import ManualCheckpointStore
        store=ManualCheckpointStore(root,volume.mount_path/"anvil-ctde-population-exports-v1"/activation,
            retention["maximum_export_bytes"],deadline)
        runtime_type=ManualSequentialRuntime
        runtime_options=dict(role_memory=memory["roles"],recovery=recovery,retain_role=store.retain,restore_role=store.restore,bounded_optimizer=True,sealed_salvage=sealed_salvage)
    runtime=runtime_type(root/"weights",load_actor=specialists,execution_ref=execution_ref,
                             activation_checkpointing=True,verify_reload=True,training_runtime_ref=TRAINING_RUNTIME_REF,
                             report=lambda role,phase:report_stage(role+"_"+phase),checkpoint_verifier=checkpoint_verifier,**runtime_options)
    journal=CooperativeJournal(SQLiteStateRepository(root/"state.sqlite"),FileSystemArtifactStore(root/"objects"))
    critic=CentralCritic(len(CooperativeEpisode(NeuralSandbox(specs[0])).critic_features()))
    options=dict(initial=specialists.initial,runtime=runtime,critic=critic,
        curriculum=AdaptiveCurriculum(seed=campaign.seed),role_replay=replay,journal=journal,authorize=authorize)
    if manual_operator:
        from hephaestus.training.anvil_manual_campaign import ManualOpportunityCampaign
        study=ManualOpportunityCampaign(campaign,**options,opportunity_protocol_ref=opportunity,recovery=recovery,recover_only=recover_only,
            report_opportunity=lambda **row:telemetry_emit("opportunity",rank=0,**row))
    elif opportunity:
        study=OpportunitySequentialCampaign(campaign,**options,opportunity_protocol_ref=opportunity,
            report_opportunity=lambda **row:telemetry_emit("opportunity",rank=0,**row))
    else:study=SequentialCTDECampaign(campaign,**options)
    start=time.monotonic()
    report_stage("cooperative_round")
    results=study.run(specs)
    roles={}
    for role in ROLES:
        row=results[-1]["roles"][role]
        receipt=journal.read(row["receipt_ref"])
        roles[role]={"checkpoint_ref":row["policy_ref"],"receipt_ref":row["receipt_ref"],
            "cold_reload_verified":receipt["checkpoint"]["cold_reload_verified"],
            "changed_parameters":receipt["receipt"]["changed_parameters"],
            "peak_cuda_allocated_bytes":receipt["receipt"]["peak_cuda_allocated_bytes"]}
    report_stage("evidence_retention")
    compact=evidence(study,results,maximum_bytes=retention["maximum_evidence_bytes"])
    from hephaestus.schemas.anvil_ctde import canonical
    with (root/"compact-evidence.json").open("xb") as stream:
        stream.write(canonical(compact));stream.flush();os.fsync(stream.fileno())
    export=None
    if retained:
        export_deadline=(deadline-timedelta(seconds=retention["review_seconds"]) if not manual_operator else deadline)
        if export_deadline is not None and datetime.now(timezone.utc)>=export_deadline:
            raise TimeoutError("no remaining population export window")
        report_stage("population_export")
        activation=os.environ["ANVIL_LIVE_ACTIVATION"]
        if not re.fullmatch(r"[a-f0-9]{40}",activation):raise PermissionError("activation differs")
        destination=volume.mount_path/"anvil-ctde-population-exports-v1"/activation
        frontier_ref=compact["document"]["frontier_ref"]
        export=export_population(root=root,journal=journal,frontier_ref=frontier_ref,
            destination=destination,maximum_bytes=retention["maximum_export_bytes"],
            deadline=export_deadline,resume_existing=manual_operator,
            progress=lambda **row:telemetry_emit("cache",rank=0,stage="population_export",**row))
        validate_export_receipt(export,frontier_ref=frontier_ref,activation=activation,maximum_bytes=retention["maximum_export_bytes"])
    report_stage("evidence_ready")
    return {"schema":"anvil.ctde-sequential-real-result.v1","plan_ref":expected_ref,
            "seed":campaign.seed,"gpu":prop.name,"vram_bytes":prop.total_memory,"pod_id":plan["pod_id"],
            "rounds":len(results),"roles":roles,"result_refs":[r["result_ref"] for r in results],
            "elapsed_seconds":time.monotonic()-start,"evidence":compact,"staging":stage,"export":export,
            "disposable":not retained,"weights_retained":retained,"optimizer_retained":retained,"production_promotion_authorized":False}

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--plan",type=Path,required=True)
    p.add_argument("--expected-plan-ref",required=True)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--manual-operator",action="store_true")
    a=p.parse_args()
    try:
        print("CTDE_SEQUENTIAL_REAL_RESULT="+json.dumps(run(json.loads(a.plan.read_bytes()),a.expected_plan_ref,a.root,manual_operator=a.manual_operator)),flush=True)
    except Exception as exc:
        from anvil_live_pod_gateway import report_worker_error
        report_worker_error(exc)
        if a.manual_operator:print("ANVIL_MANUAL_FAILURE_DETAIL="+str(exc),file=sys.stderr,flush=True)
        from anvil_live_pod_gateway import diagnostic_reason
        telemetry_emit("failure",rank=0,reason=diagnostic_reason(str(exc).encode(),"nonzero_exit"),exception=type(exc).__name__)
        for frame in traceback.extract_tb(exc.__traceback__)[-12:]:
            name=Path(frame.filename).name
            if re.fullmatch(r"[A-Za-z0-9_]{1,80}\.py",name) and re.fullmatch(r"[A-Za-z0-9_<>]{1,80}",frame.name):
                print(f"ANVIL_WORKER_FRAME={name}:{frame.lineno}:{frame.name}",file=sys.stderr,flush=True)
                telemetry_emit("frame",rank=0,frame=f"{name}:{frame.lineno}:{frame.name}")
        sys.exit(1)
