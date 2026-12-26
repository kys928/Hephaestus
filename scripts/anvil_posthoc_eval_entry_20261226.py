"""One native/guarded scalar comparison, no Global or model payload."""
import argparse,contextlib,io,json,os,re,subprocess,sys,stat,resource,ctypes,shutil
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

ARMS=("native","common","landlock_only","seccomp_only","full")
def common_guard():
    import anvil_landlock_staging_20261226 as guard
    hard=resource.getrlimit(resource.RLIMIT_NOFILE)[0]
    if hard==resource.RLIM_INFINITY or hard>10**7:raise PermissionError("unsafe fd ceiling")
    os.closerange(3,int(hard))
    if guard.LIBC.prctl(guard.PR_SET_NO_NEW_PRIVS,1,0,0,0)!=0:raise PermissionError("no_new_privs unavailable")
def isolate(mode,work):
    # Partial guards are diagnostic only. No volume attached.
    # Production restrict_inference remains byte-for-byte unchanged.
    no_global()
    if mode=="native":return None
    if mode=="common":common_guard();return {"common_only":True}
    import anvil_landlock_staging_20261226 as guard
    if mode=="seccomp_only":
        lib=guard._seccomp_library();common_guard();guard._metadata_filter(lib,inference=True)
        return {"metadata_blocked":True,"landlock_applied":False}
    ro,exe=runtime_paths()
    if mode=="landlock_only":
        original=guard._metadata_filter
        guard._metadata_filter=lambda *a,**k:None
        try:receipt=guard.restrict_inference(work,Path("/dev/shm"),runtime_ro=ro,runtime_exec=exe)
        finally:guard._metadata_filter=original
        receipt["metadata_blocked"]=False
        return receipt
    if mode=="full":return guard.restrict_inference(work,Path("/dev/shm"),runtime_ro=ro,runtime_exec=exe)
    raise PermissionError("invalid arm")
def direct_driver():
    # Call the CUDA driver directly after the original torch predicate so
    # diagnostic initialization cannot alter that predicate.
    try:
        lib=ctypes.CDLL("libcuda.so.1")
        lib.cuInit.argtypes=[ctypes.c_uint];lib.cuInit.restype=ctypes.c_int
        code=lib.cuInit(0);name=ctypes.c_char_p()
        lib.cuGetErrorName.argtypes=[ctypes.c_int,ctypes.POINTER(ctypes.c_char_p)];lib.cuGetErrorName.restype=ctypes.c_int
        status=lib.cuGetErrorName(code,ctypes.byref(name))
        value=name.value.decode("ascii",errors="replace") if status==0 and name.value else None
        if value and not re.fullmatch(r"CUDA_[A-Z0-9_]{1,100}",value):value=None
        return {"call":"cuInit","code":code,"name":value,"errno":None,"exception":None}
    except Exception as e:
        err=getattr(e,"errno",None)
        return {"call":"cuInit","code":None,"name":None,"errno":err if type(err) is int else None,"exception":type(e).__name__}
def device_paths():
    names=[]
    for p in sorted(Path("/dev").glob("nvidia*")):
        if p.is_symlink():continue
        if stat.S_ISCHR(p.stat().st_mode):names.append(p)
        elif p.name=="nvidia-caps" and p.is_dir():
            names.extend(x for x in sorted(p.glob("nvidia-cap*")) if not x.is_symlink() and stat.S_ISCHR(x.stat().st_mode))
    out=[]
    for p in names:
        if not re.fullmatch(r"/dev/(?:nvidia[0-9]+|nvidiactl|nvidia-uvm|nvidia-uvm-tools|nvidia-modeset|nvidia-caps/nvidia-cap[0-9]+)",str(p)):continue
        info=p.stat();entry={"path":str(p),"major":os.major(info.st_rdev),"minor":os.minor(info.st_rdev),"mode":info.st_mode&0o777,"open_errno":None,"open_rw":False}
        try:
            fd=os.open(p,os.O_RDWR|os.O_CLOEXEC|os.O_NOFOLLOW);os.close(fd);entry["open_rw"]=True
        except OSError as e:entry["open_errno"]=e.errno
        out.append(entry)
    return out
def arm(mode,work):
    no_global();work=Path(work)
    if mode not in ARMS:raise PermissionError("invalid arm")
    os.environ.update(HOME=str(work),TMPDIR=str(work),XDG_CACHE_HOME=str(work/"cache"),PYTHONDONTWRITEBYTECODE="1")
    guard=None;out=io.StringIO();device=None;diag=None
    with contextlib.redirect_stdout(out):
        try:
            try:guard=isolate(mode,work)
            except Exception as e:_cuda_diag("guard_install",{},e);raise
            torch,device=cuda_admit()
            cuda_scalar(torch,device)
        except Exception:
            lines=[v for v in out.getvalue().splitlines() if v.startswith("ANVIL_EVAL_CUDA_DIAGNOSTIC=")]
            if len(lines)!=1:raise
            diag=json.loads(lines[0].split("=",1)[1])
    driver=direct_driver() if not diag or diag["step"]!="guard_install" else None
    nodes=device_paths() if not diag or diag["step"]!="guard_install" else []
    return {"arm":mode,"status":"failed" if diag else "passed","guard":guard,"device":device,"scalar_probe":diag is None,"diagnostic":diag,"driver":driver,"device_nodes":nodes}
def trace_capability(root):
    tool=shutil.which("strace")
    if tool is None:return None,"not_installed"
    try:
        p=subprocess.run([tool,"--kill-on-exit","-qq","-f","-yy","-e","trace=%file,ioctl,fcntl,flock,memfd_create,shmget,shmat,shmctl","-e","status=failed","-o",str(root/"trace-test"),"/bin/true"],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=5,check=False)
        return (tool,"available") if p.returncode==0 else (None,"unavailable")
    except (OSError,subprocess.TimeoutExpired):return None,"unavailable"
def trace_summary(path):
    if not path.is_file():return {"records":[],"truncated":False}
    cap=2*1024*1024;by={}
    with path.open("rb") as f:raw=f.read(cap+1)
    truncated=len(raw)>cap;raw=raw[:cap]
    for line in raw.decode(errors="replace").splitlines():
        errno=re.search(r"= -1 (EACCES|EPERM|EROFS|ENODEV|ENXIO)(?: |$)",line)
        call=re.search(r"\b([a-zA-Z0-9_]+)\(",line)
        if not errno or not call:continue
        paths=re.findall(r'"(/[^"\\]*)"|<(/[^>\\]*)>',line)
        value=None
        for quoted,fd in paths:
            candidate=quoted or fd
            if len(candidate)<=240 and re.fullmatch(r"/(?:dev(?:/[A-Za-z0-9_./:+-]+)?|proc/(?:driver/nvidia|self|devices)(?:/[A-Za-z0-9_./:+-]+)?|sys(?:/[A-Za-z0-9_./:+-]+)?|usr/(?:lib|local/cuda)(?:[A-Za-z0-9_./:+-]*)|etc(?:/[A-Za-z0-9_./:+-]+)?|tmp(?:/[A-Za-z0-9_./:+-]+)?|var/tmp(?:/[A-Za-z0-9_./:+-]+)?)",candidate):
                value=candidate;break
        key=(call.group(1),value,errno.group(1));by[key]=by.get(key,0)+1
        if len(by)>100:truncated=True;break
    return {"records":[{"syscall":k[0],"path":k[1],"errno":k[2],"count":n} for k,n in list(by.items())[:100]],"truncated":truncated}
def coordinator(root,deadline):
    root=Path(root);no_global()
    if root.stat().st_mode&0o077 or root.resolve()!=root:raise PermissionError("private scratch required")
    evidence=root/"evidence";evidence.mkdir(mode=0o700,exist_ok=False)
    tracer,trace_status=trace_capability(root);rows=[]
    for index,mode in enumerate(ARMS):
        work=root/mode;work.mkdir(mode=0o700,exist_ok=False)
        print("ANVIL_EVAL_STAGE=scalar_"+mode,flush=True)
        remaining=(deadline-now()).total_seconds()-15
        path=root/("trace-"+mode)
        cmd=[sys.executable,"-u",str(Path(__file__).resolve()),"--arm",mode,"--root",str(work),"--deadline",deadline.isoformat()]
        def failed(step,exception):return {"arm":mode,"status":"failed","guard":None,"device":None,"scalar_probe":False,"diagnostic":{"step":step,"exception":exception,"errno":None,"path":None,"observed":{},"hints":[]},"driver":None,"device_nodes":[]}
        try:
            if remaining<=0:raise subprocess.TimeoutExpired(cmd,0)
            p=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=min(32,max(0.1,remaining/(len(ARMS)-index))),check=False)
            lines=[line for line in p.stdout.decode(errors="replace").splitlines() if line.startswith("ANVIL_SCALAR_ARM=")]
            row=failed("arm_exit","RuntimeError") if p.returncode!=0 or len(lines)!=1 else json.loads(lines[0].split("=",1)[1])
        except subprocess.TimeoutExpired:row=failed("arm_deadline","TimeoutError")
        row["trace"]=trace_summary(path);rows.append(row)
    # Optional trace is strictly separate; the primary factorial is never
    # run under ptrace, which could itself alter driver initialization.
    trace={"records":[],"truncated":False}
    remaining=(deadline-now()).total_seconds()-10
    if tracer and remaining>5:
        mode="full";work=root/"traced-full";work.mkdir(mode=0o700,exist_ok=False);path=root/"trace-full-extra"
        cmd=[tracer,"--kill-on-exit","-qq","-f","-yy","-e","trace=%file,ioctl,fcntl,flock,memfd_create,shmget,shmat,shmctl","-e","status=failed","-o",str(path),sys.executable,"-u",str(Path(__file__).resolve()),"--arm",mode,"--root",str(work),"--deadline",deadline.isoformat()]
        try:
            p=subprocess.run(cmd,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=min(20,remaining),check=False)
            trace_status="trace_exited" if p.returncode==0 else "trace_failed"
        except (OSError,subprocess.TimeoutExpired):trace_status="trace_failed"
        trace=trace_summary(path)
    elif tracer:trace_status="insufficient_time"
    packet={"schema":"anvil.cuda-guard-factorial.v1","purpose":"same_sku_guard_layer_isolation","global_mounted":False,"model_loaded":False,"inference_executed":False,"training_executed":False,"global_write_attempted":False,"trace_status":trace_status,"trace":trace,"arms":rows}
    raw=canonical(packet);p=evidence/"result.json"
    with p.open("xb") as f:f.write(raw);f.flush();os.fsync(f.fileno())
    if p.read_bytes()!=raw:raise RuntimeError("diagnostic packet differs")
    print("ANVIL_EVAL_RESULT="+sha256(raw).hexdigest(),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",required=True);p.add_argument("--deadline",required=True);p.add_argument("--arm",choices=ARMS);x=p.parse_args()
    d=datetime.fromisoformat(x.deadline)
    try:
        if now()>=d:raise TimeoutError("expired probe")
        if x.arm:print("ANVIL_SCALAR_ARM="+json.dumps(arm(x.arm,x.root),separators=(",",":")),flush=True)
        else:coordinator(x.root,d)
    except Exception as e:
        print("ANVIL_EVAL_EXCEPTION="+type(e).__name__,flush=True);raise SystemExit(1) from None
