"""Fixed coordinator for isolated staging and separate local-only inference.
No model imports in coordinator, no provider credentials, no Global mutation.
"""
import argparse,json,os,re,subprocess,sys,threading
from datetime import datetime,timezone,timedelta
from pathlib import Path
from hashlib import sha256
from hephaestus.schemas.anvil_ctde import canonical,digest
MAX=32*1024*1024
STAGES={"base_stage","trained_stage","adapter_stage","stage_receipt","stage_receipt_written","stage_child_exit","inference_child_start","inference_guard_start","inference_guard_installed","inference_preflight_guard_start","inference_preflight_guard_installed","inference_preflight_cuda","cuda_probe","frozen_actor_setup","paired_rollout","retention"} | {"adapter_"+r+"_"+p for r in ("judge","diagnosis","planner","controller","evaluator") for p in ("open","copy","verified")}
def proc_guard_proof(guard):
    return guard.get("global_open_read_write_denied") is True and guard.get("proc_task_write_scope")=="self_numeric_task_only" and guard.get("proc_task_write_mask")==(1<<1|1<<14) and guard.get("proc_thread_comm_verified") is True
def remaining(deadline):return (deadline-datetime.now(timezone.utc)).total_seconds()
def write_packet(path,raw):
    if len(raw)>MAX:raise ValueError("private packet ceiling")
    with path.open("xb") as f:f.write(raw);f.flush();os.fsync(f.fileno())
    if path.read_bytes()!=raw:raise RuntimeError("packet readback differs")
def infer_child(staged,work,deadline,stage_ref,preflight_path,preflight_ref):
    from anvil_posthoc_split_worker_20261226 import infer
    proof=json.loads(Path(preflight_path).read_bytes())
    if digest(proof)!=preflight_ref or proof.get("schema")!="anvil.early-cuda-admission.v1" or proof.get("scalar_probe") is not True or proof.get("model_loaded") is not False or not proc_guard_proof(proof["guard"]):
        raise PermissionError("early CUDA proof differs")
    # Guard is applied inside infer before torch or the model loader runs.
    os.environ.update(HOME=str(work),TMPDIR=str(work),XDG_CACHE_HOME=str(work/"cache"),
        HF_HOME=str(work/"hf"),TRITON_CACHE_DIR=str(work/"triton"),TORCH_HOME=str(work/"torch"),
        HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",PYTHONDONTWRITEBYTECODE="1")
    # work must be empty at guard admission; evidence is created only on first row.
    evidence=work/"evidence"
    def retain(row):
        evidence.mkdir(mode=0o700,exist_ok=True)
        packet={"row_ref":digest(row),"row":row};name=packet["row_ref"][7:]+".json"
        write_packet(evidence/name,canonical(packet))
        print("ANVIL_EVAL_ROW="+name,flush=True)
        return True
    result=infer(staged,work,deadline,stage_ref,retain)
    if result['inference_device']!=proof['device'] or result['inference_guard']['physical_gpu_nodes']!=proof['guard']['physical_gpu_nodes']:raise PermissionError('evaluation GPU differs from early admission')
    result['early_cuda_admission']=proof
    evidence.mkdir(mode=0o700,exist_ok=True)
    data=canonical(result);write_packet(evidence/"result.json",data)
    print("ANVIL_EVAL_RESULT="+sha256(data).hexdigest(),flush=True)
def stage_child(root,deadline):
    from anvil_posthoc_split_worker_20261226 import stage
    os.environ.update(HOME=str(root),TMPDIR=str(root),PYTHONDONTWRITEBYTECODE="1",
                      HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    stage(root,deadline)
def process(args,deadline,on_line,*,program=None):
    if remaining(deadline)<=0:raise TimeoutError("child deadline expired")
    p=subprocess.Popen([sys.executable,"-u",str(Path(program or __file__).resolve()),*args],
        stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,close_fds=True)
    timer=threading.Timer(max(0,remaining(deadline)),p.kill);timer.daemon=True;timer.start()
    try:
        for line in p.stdout:
            if len(line)>MAX:raise ValueError("child line ceiling")
            on_line(line.decode("utf-8",errors="replace").strip())
        code=p.wait(timeout=10)
        if code!=0:raise RuntimeError("isolated child failed")
    finally:
        timer.cancel()
        if p.poll() is None:p.kill();p.wait(timeout=10)
def coordinator(root,deadline):
    root=Path(root)
    if root.resolve()!=root or root.stat().st_mode&0o077:raise PermissionError("private scratch required")
    staged=root/"staged";work=root/"inference";out=root/"evidence";pre=root/"admission"
    for p in (staged,work,out,pre):p.mkdir(mode=0o700,exist_ok=False)
    preflight_ref=None
    def pre_event(line):
        nonlocal preflight_ref
        if line.startswith("ANVIL_EVAL_PREFLIGHT_RECEIPT="):
            value=line.split("=",1)[1]
            if not re.fullmatch(r"sha256:[a-f0-9]{64}",value) or preflight_ref:raise PermissionError("early receipt differs")
            preflight_ref=value
        elif line.startswith("ANVIL_EVAL_STAGE=") and line.split("=",1)[1] in STAGES:print(line,flush=True)
        elif line.startswith("ANVIL_EVAL_CUDA_DIAGNOSTIC=") and len(line)<4096:print(line,flush=True)
        elif line.startswith("ANVIL_EVAL_EXCEPTION=") and re.fullmatch(r"ANVIL_EVAL_EXCEPTION=[A-Za-z_]{1,60}",line):print(line,flush=True)
    from time import monotonic
    preflight_started=monotonic()
    preflight_deadline=min(deadline-timedelta(minutes=12),datetime.now(timezone.utc)+timedelta(minutes=3))
    process(["--preflight","--root",str(pre),"--deadline",preflight_deadline.isoformat()],preflight_deadline,pre_event)
    proof=json.loads((pre/"preflight.json").read_bytes())
    if not preflight_ref or digest(proof)!=preflight_ref or proof.get("scalar_probe") is not True or proof.get("model_loaded") is not False or not proc_guard_proof(proof["guard"]):
        raise PermissionError("early CUDA admission missing or failed")
    print("ANVIL_EVAL_STAGE_EVIDENCE="+json.dumps({"phase":"early_cuda_admission","bytes":len((pre/"preflight.json").read_bytes()),"files":1,"seconds":round(monotonic()-preflight_started,3),"receipt_ref":preflight_ref}),flush=True)
    stage_ref=None
    def stage_event(line):
        nonlocal stage_ref
        if line.startswith("ANVIL_EVAL_STAGE_RECEIPT="):
            value=line.split("=",1)[1]
            if not re.fullmatch(r"sha256:[a-f0-9]{64}",value) or stage_ref:raise PermissionError("stage ref differs")
            stage_ref=value
        elif line.startswith("ANVIL_EVAL_STAGE=") and line.split("=",1)[1] in STAGES:print(line,flush=True)
        elif line.startswith(("ANVIL_EVAL_ADAPTER_FAILURE=","ANVIL_EVAL_STAGE_EVIDENCE=")) and len(line)<4096:print(line,flush=True)
        elif line.startswith("ANVIL_EVAL_CUDA_DIAGNOSTIC=") and len(line)<4096:print(line,flush=True)
        elif line.startswith("ANVIL_EVAL_EXCEPTION=") and re.fullmatch(r"ANVIL_EVAL_EXCEPTION=[A-Za-z_]{1,60}",line):print(line,flush=True)
    # Preserve a minimum eight-minute inference window; no futile model
    # load if transfer consumed the complete work lease.
    stage_deadline=deadline-timedelta(minutes=8)
    process(["--stage","--root",str(staged),"--deadline",stage_deadline.isoformat()],stage_deadline,stage_event)
    if not stage_ref or digest(json.loads((staged/"stage_receipt.json").read_bytes()))!=stage_ref:raise PermissionError("stage receipt absent")
    print("ANVIL_EVAL_STAGE=stage_child_exit",flush=True)
    completed=[]
    def infer_event(line):
        if line.startswith("ANVIL_EVAL_ROW="):
            name=line.split("=",1)[1]
            if not re.fullmatch(r"[a-f0-9]{64}\.json",name) or name in completed:raise PermissionError("row signal differs")
            path=work/"evidence"/name
            if path.resolve(strict=True)!=path or path.is_symlink() or path.stat().st_size>MAX:raise PermissionError("row path differs")
            raw=path.read_bytes();packet=json.loads(raw)
            if packet["row_ref"]!=digest(packet["row"]) or name!=packet["row_ref"][7:]+".json":raise PermissionError("row hash differs")
            write_packet(out/name,raw);completed.append(name);print(line,flush=True)
        elif line.startswith("ANVIL_EVAL_RESULT="):
            ref=line.split("=",1)[1];path=work/"evidence"/"result.json"
            if path.resolve(strict=True)!=path or path.is_symlink() or path.stat().st_size>MAX:raise PermissionError("result path differs")
            raw=path.read_bytes()
            if sha256(raw).hexdigest()!=ref or len(completed)!=2:raise PermissionError("paired result signal differs")
            write_packet(out/"result.json",raw);print(line,flush=True)
        elif line.startswith("ANVIL_EVAL_STAGE=") and line.split("=",1)[1] in STAGES:print(line,flush=True)
        elif line.startswith("ANVIL_EVAL_CUDA_DIAGNOSTIC=") and len(line)<4096:print(line,flush=True)
        elif line.startswith("ANVIL_EVAL_EXCEPTION=") and re.fullmatch(r"ANVIL_EVAL_EXCEPTION=[A-Za-z_]{1,60}",line):print(line,flush=True)
    print("ANVIL_EVAL_STAGE=inference_child_start",flush=True)
    process(["--infer","--root",str(work),"--staged",str(staged),"--stage-ref",stage_ref,"--preflight-path",str(pre/"preflight.json"),"--preflight-ref",preflight_ref,"--deadline",deadline.isoformat()],deadline,infer_event)
    if len(completed)!=2 or not (out/"result.json").is_file():raise PermissionError("paired evidence missing")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",required=True);p.add_argument("--deadline",required=True)
    p.add_argument("--stage",action="store_true");p.add_argument("--infer",action="store_true");p.add_argument("--preflight",action="store_true");p.add_argument("--staged");p.add_argument("--stage-ref");p.add_argument("--preflight-path");p.add_argument("--preflight-ref")
    x=p.parse_args();d=datetime.fromisoformat(x.deadline)
    try:
        if sum((x.stage,x.infer,x.preflight))>1:raise PermissionError("invalid mode")
        if x.preflight:
            from anvil_posthoc_split_worker_20261226 import early_cuda_probe
            os.environ.update(HOME=x.root,TMPDIR=x.root,XDG_CACHE_HOME=str(Path(x.root)/"cache"),PYTHONDONTWRITEBYTECODE="1")
            early_cuda_probe(x.root,d)
        elif x.stage:stage_child(x.root,d)
        elif x.infer:infer_child(x.staged,x.root,d,x.stage_ref,x.preflight_path,x.preflight_ref)
        else:coordinator(x.root,d)
    except Exception as e:
        print("ANVIL_EVAL_EXCEPTION="+type(e).__name__,flush=True);raise SystemExit(1) from None
