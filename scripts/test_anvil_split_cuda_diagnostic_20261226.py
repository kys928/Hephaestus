"""Offline exact predicate regression and sanitized diagnostic custody.
There is no GPU/model load or paid action in this test."""
import contextlib,io,json,sys,os,tempfile,subprocess
from pathlib import Path
from types import SimpleNamespace
from anvil_posthoc_split_worker_20261226 import cuda_admit,cuda_scalar
from anvil_posthoc_eval_gateway_20261226 import validate_cuda_diagnostic

def fixture(**changes):
    prop=SimpleNamespace(name="NVIDIA RTX PRO 6000 Blackwell Server Edition",total_memory=96*1024**3,major=12,minor=0)
    cuda=SimpleNamespace(device_count=lambda:1,is_available=lambda:True,is_bf16_supported=lambda:True,get_device_properties=lambda i:prop)
    t=SimpleNamespace(__version__="2.8.0+cu128",version=SimpleNamespace(cuda="12.8"),cuda=cuda)
    for k,v in changes.items():
        target,_,attr=k.rpartition(".");owner={"":t,"version":t.version,"cuda":cuda,"prop":prop}[target]
        setattr(owner,attr,v)
    return t

def record(t,expected,exc=PermissionError,scalar=False):
    stdout=io.StringIO()
    with contextlib.redirect_stdout(stdout):
        try:
            if scalar:cuda_scalar(t,{"logical_devices":1})
            else:cuda_admit(t)
        except exc:pass
        else:raise AssertionError("fail-closed CUDA test admitted")
    text=stdout.getvalue().strip()
    assert text.startswith("ANVIL_EVAL_CUDA_DIAGNOSTIC=")
    row=validate_cuda_diagnostic(json.loads(text.split("=",1)[1]))
    assert row["step"]==expected,row
    return row

def deny(*a,**k):raise PermissionError(13,"permission denied","/dev/nvidia-uvm")
for key,value,step in (
    ("__version__","2.7.0", "torch_version"),("version.cuda","12.7","compiled_cuda"),
    ("cuda.device_count",lambda:0,"cuda_device_count"),("cuda.device_count",lambda:2,"cuda_device_count"),
    ("cuda.is_available",lambda:False,"cuda_is_available"),("cuda.is_bf16_supported",lambda:False,"cuda_bf16"),
    ("prop.name","NVIDIA RTX 5090","gpu_name"),("prop.total_memory",48*1024**3,"gpu_memory"),("prop.major",8,"gpu_compute_capability"),
):record(fixture(**{key:value}),step)
row=record(fixture(**{"cuda.get_device_properties":deny}),"cuda_device_properties")
assert row["errno"]==13 and row["path"]=="/dev/nvidia-uvm" and set(row["hints"])=={"permission denied","nvidia-uvm"}
def unsafe(*a,**k):raise PermissionError(1,"private token secret","/workspace-global/private")
row=record(fixture(**{"cuda.device_count":unsafe}),"cuda_device_count")
assert row["errno"]==1 and row["path"] is None and not row["hints"]
assert "secret" not in json.dumps(row)
t=fixture();assert cuda_admit(t)[1]["compute_capability"]==[12,0]
t.ones=deny;t.float32="dtype";record(t,"cuda_scalar_allocate",scalar=True)
for field,value in (("path","/workspace-global/private"),("observed",{"secret":"invalid"}),("step","surprise")):
    invalid=dict(row);invalid[field]=value
    try:validate_cuda_diagnostic(invalid)
    except PermissionError:pass
    else:raise AssertionError("unsafe diagnostic admitted")
if "--pinned-cpu-guard-child" in sys.argv:
    from anvil_posthoc_split_worker_20261226 import runtime_paths
    from anvil_landlock_staging_20261226 import restrict_inference
    root=Path(sys.argv[-1]);ro,exe=runtime_paths()
    os.environ.update(HOME=str(root),TMPDIR=str(root),XDG_CACHE_HOME=str(root/"cache"),PYTHONDONTWRITEBYTECODE="1")
    guard=restrict_inference(root,Path("/dev/shm"),runtime_ro=ro,runtime_exec=exe,require_gpu=False)
    assert guard["global_open_read_write_denied"] is True
    buf=io.StringIO()
    with contextlib.redirect_stdout(buf):
        try:cuda_admit()
        except PermissionError:pass
        else:raise AssertionError("CPU admitted as GPU")
    row=validate_cuda_diagnostic(json.loads(buf.getvalue().strip().split("=",1)[1]))
    print("PINNED_GUARDED_CPU_CUDA_OBSERVATION="+json.dumps(row),flush=True)
    assert row["step"]=="cuda_device_count" and row["observed"]["logical_devices"]==0,row
if "--pinned-native-cpu" in sys.argv:
    import torch
    assert torch.__version__=="2.8.0+cu128" and torch.version.cuda=="12.8"
    row=record(torch,"cuda_device_count")
    assert row["observed"]["logical_devices"]==0
    print("PINNED_CPU_CUDA_OBSERVATION="+json.dumps(row))
    with tempfile.TemporaryDirectory() as work:
        subprocess.run([sys.executable,__file__,"--pinned-cpu-guard-child",work],check=True)

print("PASS: exact CUDA predicates, fail-closed native errors, bounded device path/errno, unsafe data rejection")
