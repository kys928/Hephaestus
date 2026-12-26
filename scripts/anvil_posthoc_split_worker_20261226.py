"""Split evaluation: stage under read-only Global policy, infer in separate
scratch-only child. No provider controls, no optimizer or promotion."""
from datetime import datetime,timezone
from hashlib import sha256
from pathlib import Path
import os,json,stat
from hephaestus.schemas.anvil_ctde import ROLES,digest,canonical
from hephaestus.production.original_cuda_identity import verified_original_roles
from hephaestus.providers.runpod.global_volume import GlobalVolumeConfig,global_role_archive_source
from hephaestus.production.anvil_ctde_sequential import SequentialSpecialists
from hephaestus.training.anvil_sequential import SequentialRuntime
from anvil_posthoc_eval_20261226 import freeze,TRAINED,RECOVERY,run_frozen
from anvil_posthoc_eval_worker_20261226 import stage_trained
from anvil_landlock_staging_20261226 import restrict_staging,restrict_inference
from anvil_landlock_base_stage_20261226 import guarded_stager
ROOT=Path("/opt/anvil-runtime/source")
GLOBAL_ID="cmw51pjsk000007l9a0mv1jga"
GLOBAL_MOUNT=Path("/workspace-global")

def check_deadline(deadline):
    if deadline.tzinfo is None or datetime.now(timezone.utc)>=deadline:raise TimeoutError("split evaluation deadline")
def read_registry():
    rb=(ROOT/"configs/models/hephaestus_role_model_stack_v1.json").read_bytes()
    plan=freeze(rb)
    return rb,plan,verified_original_roles(plan["registry_ref"])[0]
def runtime_paths():
    # Allowlisted operating-system/runtime trees only, no broad /workspace.
    ro=tuple(Path(p).resolve(strict=True) for p in ("/etc","/proc","/sys") if Path(p).exists())
    exe=tuple(Path(p).resolve(strict=True) for p in ("/usr","/opt/anvil-runtime") if Path(p).exists())
    return ro,exe

def copy_adapter(stream,dst,expected_bytes,expected_sha,deadline):
    h=sha256();n=0
    with os.fdopen(os.open(dst,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o400),"wb") as out:
        while True:
            check_deadline(deadline);piece=stream.read(1<<20)
            if not piece:break
            n+=len(piece)
            if n>expected_bytes:raise ValueError("adapter_archive_length_exceeds_registry")
            h.update(piece);out.write(piece)
        out.flush();os.fsync(out.fileno())
    if n!=expected_bytes:raise ValueError("adapter_archive_length_mismatch")
    if h.hexdigest()!=expected_sha:raise PermissionError("adapter_archive_sha256_mismatch")
    if dst.stat().st_mode&0o777!=0o400:raise PermissionError("adapter_local_mode_mismatch")
    readback=sha256()
    with dst.open("rb") as f:
        for piece in iter(lambda:f.read(1<<20),b""):
            check_deadline(deadline);readback.update(piece)
    if readback.hexdigest()!=expected_sha:raise PermissionError("adapter_local_sha256_mismatch")
    return {"bytes":n,"sha256":expected_sha}

class LocalAdapterSource:
    """Only registered, staged adapter archives; no connected provider."""
    def __init__(self,root,stack,receipts):
        root=Path(root)
        if root.resolve(strict=True)!=root or root.is_symlink():raise PermissionError("canonical local adapter root required")
        self.root=root;self.entries={}
        if set(receipts)!=set(ROLES):raise PermissionError("adapter staging roster differs")
        for role in ROLES:
            spec=stack.resolve(role);receipt=receipts[role]
            if receipt!={"bytes":spec.adapter.bytes,"sha256":spec.adapter.sha256}:raise PermissionError("adapter staged identity differs")
            self.entries[spec.adapter.s3_key]=(role,receipt)
    def get_object(self,*,Bucket,Key):
        if Bucket!="local-verified-adapters" or Key not in self.entries:raise PermissionError("unregistered adapter")
        role,receipt=self.entries[Key];p=self.root/(role+".tar.gz")
        if p.resolve(strict=True)!=p or p.is_symlink() or p.stat().st_size!=receipt["bytes"] or not stat.S_ISREG(p.stat().st_mode):
            raise PermissionError("local adapter bytes or path differ")
        return {"Body":os.fdopen(os.open(p,os.O_RDONLY|os.O_NOFOLLOW),"rb")}

def stage(root,deadline):
    root=Path(root);check_deadline(deadline)
    rb,plan,stack=read_registry()
    manifest=json.loads((ROOT/"configs/models/anvil_sequential_model_files.json").read_bytes())
    # Load exact pinned staging helper before restricting filesystem metadata.
    stager=guarded_stager(ROOT/"scripts/anvil_ctde_sequential_stage.py")
    volume=GlobalVolumeConfig(GLOBAL_ID)
    ro,exe=runtime_paths()
    guard=restrict_staging(root,GLOBAL_MOUNT,runtime_ro=ro,runtime_exec=exe)
    from time import monotonic
    adapter_started=monotonic()
    print("ANVIL_EVAL_STAGE=adapter_stage",flush=True)
    adapters=root/"archives";adapters.mkdir(mode=0o700)
    source=global_role_archive_source(volume,stack);receipts={}
    for role in ROLES:
        spec=stack.resolve(role);step="archive_open";body=None
        try:
            print("ANVIL_EVAL_STAGE=adapter_"+role+"_open",flush=True)
            body=source.get_object(Bucket=GLOBAL_ID,Key=spec.adapter.s3_key)["Body"]
            step="archive_copy"
            print("ANVIL_EVAL_STAGE=adapter_"+role+"_copy",flush=True)
            receipts[role]=copy_adapter(body,adapters/(role+".tar.gz"),spec.adapter.bytes,spec.adapter.sha256,deadline)
            print("ANVIL_EVAL_STAGE=adapter_"+role+"_verified",flush=True)
        except Exception as e:
            codes={"adapter_archive_length_mismatch","adapter_archive_length_exceeds_registry","adapter_archive_sha256_mismatch","adapter_local_mode_mismatch","adapter_local_sha256_mismatch"}
            detail=str(e) if str(e) in codes else None
            print("ANVIL_EVAL_ADAPTER_FAILURE="+json.dumps({"role":role,"step":step,"exception":type(e).__name__,"errno":getattr(e,"errno",None),
                "detail":detail,"archive_sha256":spec.adapter.sha256,"expected_bytes":spec.adapter.bytes}),flush=True)
            raise
        finally:
            if body is not None:body.close()
    adapter_receipt={"schema":"anvil.adapter-stage.v1","roles":receipts}
    (root/"adapter_receipt.json").write_bytes(canonical(adapter_receipt))
    if json.loads((root/"adapter_receipt.json").read_bytes())!=adapter_receipt:raise RuntimeError("adapter receipt readback differs")
    print("ANVIL_EVAL_STAGE_EVIDENCE="+json.dumps({"phase":"adapter_stage","bytes":sum(x["bytes"] for x in receipts.values()),"files":len(receipts),"seconds":round(monotonic()-adapter_started,3),"receipt_ref":digest(adapter_receipt)}),flush=True)
    print("ANVIL_EVAL_STAGE=base_stage",flush=True)
    cache=root/"base-cache";base=stager(manifest,cache,volume=volume,deadline=deadline)
    print("ANVIL_EVAL_STAGE_EVIDENCE="+json.dumps({"phase":"base_stage","bytes":base.get("payload_bytes"),"files":base.get("files"),"seconds":base.get("seconds"),"receipt_ref":digest(base)}),flush=True)
    print("ANVIL_EVAL_STAGE=trained_stage",flush=True)
    weights=root/"weights";weights.mkdir(mode=0o700)
    _,trained=stage_trained(GLOBAL_MOUNT/"anvil-ctde-population-exports-v1"/RECOVERY/"weights",weights,deadline)
    print("ANVIL_EVAL_STAGE_EVIDENCE="+json.dumps({"phase":"trained_stage","bytes":trained.get("source_bytes_read"),"files":trained.get("files"),"seconds":trained.get("seconds"),"receipt_ref":digest(trained)}),flush=True)
    print("ANVIL_EVAL_STAGE=stage_receipt",flush=True)
    done={"schema":"anvil.split-staged.v1","plan_ref":digest(plan),"guard":guard,
          "base":base,"trained":trained,"adapters":receipts,"trained_refs":TRAINED}
    path=root/"stage_receipt.json";path.write_bytes(canonical(done))
    with path.open("rb") as f:os.fsync(f.fileno())
    if json.loads(path.read_bytes())!=done:raise RuntimeError("stage receipt readback differs")
    print("ANVIL_EVAL_STAGE=stage_receipt_written",flush=True)
    print("ANVIL_EVAL_STAGE_RECEIPT="+digest(done),flush=True)

def local_checkpoint_verifier(weights):
    entries={}
    for role,ref in TRAINED.items():
        path=weights/("policy-"+ref[7:])
        if path.resolve(strict=True)!=path or path.is_symlink():raise PermissionError("local weight directory differs")
        doc=json.loads((path/"manifest.json").read_bytes())
        if digest(doc)!=ref or doc["role"]!=role:raise PermissionError("staged role identity differs")
        model_files={k:v for k,v in doc["files"].items() if k.startswith("model/")}
        if not model_files:raise PermissionError("staged model payload missing")
        entries[path]=(doc,model_files)
    def verifier(path):
        path=Path(path)
        if path not in entries:raise PermissionError("unadmitted local model")
        doc,files=entries[path]
        actual={}
        for f in path.rglob("*"):
            if f.is_symlink():raise PermissionError("linked local model")
            if f.is_file() and f.name!="manifest.json":actual[f.relative_to(path).as_posix()]=f.stat().st_size
        if actual!={n:x["bytes"] for n,x in files.items()} or json.loads((path/"manifest.json").read_bytes())!=doc:
            raise PermissionError("staged model receipt differs")
        return doc
    return verifier

def _cuda_diag(step,observed,exc):
    # No raw runtime message or arbitrary path enters the retained record.
    # Record the exact API/predicate, typed observations, errno and known
    # local driver/device path where available.
    import re
    filename=getattr(exc,"filename",None)
    path=str(filename) if filename is not None else None
    if path and not re.fullmatch(r"/dev/(?:nvidia[0-9]+|nvidiactl|nvidia-uvm|nvidia-uvm-tools|nvidia-modeset|nvidia-caps/nvidia-cap[0-9]+)",path):path=None
    err=getattr(exc,"errno",None)
    if type(err) is not int:err=None
    msg=str(exc).lower()
    hints=("permission denied","operation not permitted","no cuda gpus","cuda driver","driver version","cuda initialization","not supported","libcuda","nvidia-uvm","device count")
    def safe(v):
        if isinstance(v,str):return v if len(v)<=128 and re.fullmatch(r"[A-Za-z0-9 .()+_-]+",v) else "<unreported>"
        return v if isinstance(v,(int,bool)) or v is None or (isinstance(v,list) and len(v)==2 and all(type(x) is int for x in v)) else None
    print("ANVIL_EVAL_CUDA_DIAGNOSTIC="+json.dumps({"step":step,"exception":type(exc).__name__,"errno":err,"path":path,
        "observed":{k:safe(v) for k,v in observed.items()},"hints":[x for x in hints if x in msg]},separators=(",",":")),flush=True)

def cuda_admit(torch_module=None):
    observed={};step="torch_import"
    try:
        if torch_module is None:
            import torch
        else:torch=torch_module
        step="torch_version";observed["torch_version"]=torch.__version__
        if observed["torch_version"]!="2.8.0+cu128":raise PermissionError("pinned torch version differs")
        step="compiled_cuda";observed["compiled_cuda"]=torch.version.cuda
        if observed["compiled_cuda"]!="12.8":raise PermissionError("pinned CUDA version differs")
        step="cuda_device_count";observed["logical_devices"]=torch.cuda.device_count()
        if observed["logical_devices"]!=1:raise PermissionError("exact single logical CUDA device required")
        step="cuda_is_available";observed["cuda_available"]=torch.cuda.is_available()
        if observed["cuda_available"] is not True:raise PermissionError("CUDA initialization unavailable")
        step="cuda_bf16";observed["bf16_supported"]=torch.cuda.is_bf16_supported()
        if observed["bf16_supported"] is not True:raise PermissionError("pinned CUDA BF16 unavailable")
        step="cuda_device_properties";prop=torch.cuda.get_device_properties(0)
        observed.update(name=prop.name,total_memory=prop.total_memory,compute_capability=[prop.major,prop.minor])
        step="gpu_name"
        if prop.name!="NVIDIA RTX PRO 6000 Blackwell Server Edition":raise PermissionError("exact qualified GPU name differs")
        step="gpu_memory"
        if prop.total_memory<90*1024**3:raise PermissionError("exact qualified GPU memory differs")
        step="gpu_compute_capability"
        if (prop.major,prop.minor)!=(12,0):raise PermissionError("exact qualified GPU SM differs")
        return torch,{"name":prop.name,"total_memory":prop.total_memory,"compute_capability":[prop.major,prop.minor],"logical_devices":1}
    except Exception as e:
        _cuda_diag(step,observed,e)
        raise

def cuda_scalar(torch,device):
    step="cuda_scalar_allocate"
    try:
        x=torch.ones((1,),device="cuda",dtype=torch.float32)
        step="cuda_scalar_sync";torch.cuda.synchronize()
        step="cuda_scalar_readback"
        if float(x.item())!=1.0:raise RuntimeError("bounded CUDA scalar differs")
        step="cuda_scalar_cleanup";del x;torch.cuda.empty_cache()
    except Exception as e:
        _cuda_diag(step,device,e);raise

def early_cuda_probe(work,deadline):
    check_deadline(deadline);work=Path(work)
    ro,exe=runtime_paths()
    print("ANVIL_EVAL_STAGE=inference_preflight_guard_start",flush=True)
    guard=restrict_inference(work,GLOBAL_MOUNT,runtime_ro=ro,runtime_exec=exe)
    print("ANVIL_EVAL_STAGE=inference_preflight_guard_installed",flush=True)
    print("ANVIL_EVAL_STAGE=inference_preflight_cuda",flush=True)
    torch,device=cuda_admit()
    # A single scalar device operation confirms the admitted device can be
    # opened under the no-Global guard. No real model or inference.
    cuda_scalar(torch,device)
    result={"schema":"anvil.early-cuda-admission.v1","guard":guard,"device":device,"scalar_probe":True,"model_loaded":False}
    path=work/"preflight.json";path.write_bytes(canonical(result))
    if json.loads(path.read_bytes())!=result:raise RuntimeError("preflight receipt differs")
    print("ANVIL_EVAL_PREFLIGHT_RECEIPT="+digest(result),flush=True)

def infer(staged,work,deadline,stage_ref,retain_row):
    staged=Path(staged);work=Path(work);check_deadline(deadline)
    rb,plan,stack=read_registry()
    stage_receipt=json.loads((staged/"stage_receipt.json").read_bytes())
    if digest(stage_receipt)!=stage_ref or stage_receipt["schema"]!="anvil.split-staged.v1" or stage_receipt["plan_ref"]!=digest(plan) or stage_receipt["trained_refs"]!=TRAINED or stage_receipt["guard"]["source_read_only_domain"] is not True:
        raise PermissionError("staging receipt differs")
    ro,exe=runtime_paths()
    # No Global file opens, only canonical staged local read-only domain,
    # distinct writable working scratch and exact GPU device endpoints.
    print("ANVIL_EVAL_STAGE=inference_guard_start",flush=True)
    guard=restrict_inference(work,GLOBAL_MOUNT,runtime_ro=(*ro,staged),runtime_exec=exe)
    print("ANVIL_EVAL_STAGE=inference_guard_installed",flush=True)
    print("ANVIL_EVAL_STAGE=cuda_probe",flush=True)
    torch,device=cuda_admit()
    manifest=json.loads((ROOT/"configs/models/anvil_sequential_model_files.json").read_bytes())
    cache=staged/"base-cache";weights=staged/"weights"
    verifier=local_checkpoint_verifier(weights)
    local=LocalAdapterSource(staged/"archives",stack,stage_receipt["adapters"])
    base=stage_receipt["base"]
    print("ANVIL_EVAL_STAGE=frozen_actor_setup",flush=True)
    specialists=SequentialSpecialists(registry_ref=plan["registry_ref"],adapter_source=local,
        bucket="local-verified-adapters",adapter_cache=work/"adapters",hf_cache={r:cache for r in ROLES},checkpoint_root=weights,
        verify_snapshot=lambda r,s,p: (base["source_sha256_verified_during_copy"] is True
            and base["local_index_verified"] is True and manifest[r]["model_id"]==s.model_id
            and manifest[r]["revision"]==s.revision and p==cache/("models--"+s.model_id.replace("/","--"))/"snapshots"/s.revision),
        checkpoint_verifier=verifier)
    if specialists.initial!=plan["teams"]["original"]:raise PermissionError("original model identities differ")
    def load_frozen(identity,training):
        check_deadline(deadline)
        if training:raise PermissionError("training prohibited")
        actor=specialists(identity,False)
        if actor.model.training or any(p.requires_grad for p in actor.model.parameters()):raise PermissionError("not frozen")
        return actor
    runtime=SequentialRuntime(weights,load_actor=load_frozen,execution_ref=digest(plan),checkpoint_verifier=verifier)
    try:
        print("ANVIL_EVAL_STAGE=paired_rollout",flush=True)
        report=run_frozen(plan,rb,runtime.policy,lambda c,a:datetime.now(timezone.utc)<deadline,retain_row,maximum_rows=2)
        if report["complete"] or report["completed_rows"]!=2 or report["reports"]["trained"]["n"]!=1:raise PermissionError("minimum paired report differs")
        return {"staging":stage_receipt,"inference_guard":guard,"inference_device":device,"report":report,"scientific_claim":False,"promotion_authorized":False,"training_executed":False}
    finally:runtime.release()
