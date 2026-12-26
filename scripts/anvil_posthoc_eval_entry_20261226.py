"""One native/guarded scalar comparison, no Global or model payload."""
import argparse,contextlib,io,json,os,re,subprocess,sys
from pathlib import Path
from datetime import datetime,timezone
from hashlib import sha256
from anvil_landlock_staging_20261226 import restrict_inference
def canonical(x):return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def now():return datetime.now(timezone.utc)
def no_global():
    # Mount configuration is independently verified by the provider controller.
    # The worker does not enumerate, read or write any Global data.
    points=[line.split(" ")[4] for line in Path("/proc/self/mountinfo").read_text().splitlines()]
    if any(p=="/workspace-global" or p.startswith("/workspace-global/") or p=="/runpod-volume" or p.startswith("/runpod-volume/") for p in points):
        raise PermissionError("unexpected workspace or Global mount")
    return True
def runtime_paths():
    # Allowlisted operating-system/runtime trees only, no broad /workspace.
    ro=tuple(Path(p).resolve(strict=True) for p in ("/etc","/proc","/sys") if Path(p).exists())
    exe=tuple(Path(p).resolve(strict=True) for p in ("/usr","/opt/anvil-runtime") if Path(p).exists())
    return ro,exe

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

def arm(mode,work):
    no_global();work=Path(work)
    if mode not in ("native","guarded"):raise ValueError("invalid arm")
    os.environ.update(HOME=str(work),TMPDIR=str(work),XDG_CACHE_HOME=str(work/"cache"),PYTHONDONTWRITEBYTECODE="1")
    guard=None;out=io.StringIO();device=None
    with contextlib.redirect_stdout(out):
        try:
            if mode=="guarded":
                ro,exe=runtime_paths()
                try:guard=restrict_inference(work,Path("/dev/shm"),runtime_ro=ro,runtime_exec=exe)
                except Exception as e:_cuda_diag("guard_install",{},e);raise
            torch,device=cuda_admit()
            cuda_scalar(torch,device)
        except Exception as e:
            lines=[v for v in out.getvalue().splitlines() if v.startswith("ANVIL_EVAL_CUDA_DIAGNOSTIC=")]
            if len(lines)!=1:raise
            diag=json.loads(lines[0].split("=",1)[1])
            return {"arm":mode,"status":"failed","guard":guard,"device":device,"scalar_probe":False,"diagnostic":diag}
    return {"arm":mode,"status":"passed","guard":guard,"device":device,"scalar_probe":True,"diagnostic":None}
def coordinator(root,deadline):
    root=Path(root);no_global()
    if root.stat().st_mode&0o077 or root.resolve()!=root:raise PermissionError("private scratch required")
    evidence=root/"evidence";evidence.mkdir(mode=0o700,exist_ok=False)
    rows=[]
    for mode in ("native","guarded"):
        work=root/mode;work.mkdir(mode=0o700,exist_ok=False)
        print("ANVIL_EVAL_STAGE=scalar_"+mode,flush=True)
        remaining=(deadline-now()).total_seconds()-10
        if remaining<=0:raise TimeoutError("no diagnostic work budget")
        try:
            p=subprocess.run([sys.executable,"-u",str(Path(__file__).resolve()),"--arm",mode,"--root",str(work),"--deadline",deadline.isoformat()],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=min(75,remaining),check=False)
            lines=[line for line in p.stdout.decode(errors="replace").splitlines() if line.startswith("ANVIL_SCALAR_ARM=")]
            if p.returncode!=0 or len(lines)!=1:
                rows.append({"arm":mode,"status":"failed","guard":None,"device":None,"scalar_probe":False,"diagnostic":{"step":"arm_exit","exception":"RuntimeError","errno":None,"path":None,"observed":{},"hints":[]}})
            else:rows.append(json.loads(lines[0].split("=",1)[1]))
        except subprocess.TimeoutExpired:
            rows.append({"arm":mode,"status":"failed","guard":None,"device":None,"scalar_probe":False,"diagnostic":{"step":"arm_deadline","exception":"TimeoutError","errno":None,"path":None,"observed":{},"hints":[]}})
    packet={"schema":"anvil.cuda-scalar-smoke.v1","purpose":"same_sku_native_guarded_comparison","global_mounted":False,"model_loaded":False,"inference_executed":False,"training_executed":False,"global_write_attempted":False,"arms":rows}
    raw=canonical(packet);p=evidence/"result.json"
    with p.open("xb") as f:f.write(raw);f.flush();os.fsync(f.fileno())
    if p.read_bytes()!=raw:raise RuntimeError("diagnostic packet differs")
    print("ANVIL_EVAL_RESULT="+sha256(raw).hexdigest(),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",required=True);p.add_argument("--deadline",required=True);p.add_argument("--arm",choices=("native","guarded"));x=p.parse_args()
    d=datetime.fromisoformat(x.deadline)
    try:
        if now()>=d:raise TimeoutError("expired probe")
        if x.arm:print("ANVIL_SCALAR_ARM="+json.dumps(arm(x.arm,x.root),separators=(",",":")),flush=True)
        else:coordinator(x.root,d)
    except Exception as e:
        print("ANVIL_EVAL_EXCEPTION="+type(e).__name__,flush=True);raise SystemExit(1) from None
