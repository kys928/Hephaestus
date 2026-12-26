"""Actual mounted archive-source plus staging guard reproduction fixture.
No real adapter weights, no RunPod access, no model load."""
from pathlib import Path
from types import SimpleNamespace
from hashlib import sha256
from datetime import datetime,timezone,timedelta
import os,json,sys,tempfile,subprocess,shutil,io,threading
from hephaestus.schemas.anvil_ctde import ROLES,canonical
from hephaestus.providers.runpod.global_volume import GlobalVolumeConfig,global_role_archive_source
from anvil_landlock_staging_20261226 import restrict_staging
from anvil_posthoc_split_worker_20261226 import copy_adapter
MOUNT=Path("/dev/shm")
BUCKET="fixture-volume"
def specs():
    return {role:SimpleNamespace(adapter=SimpleNamespace(s3_key="fixture/"+role,sha256=sha256(("archive:"+role).encode()).hexdigest(),bytes=len(("archive:"+role).encode()))) for role in ROLES}
def stack():
    rows=specs();return SimpleNamespace(resolve=lambda role:rows[role])
def child(root):
    root=Path(root);st=stack();volume=GlobalVolumeConfig(BUCKET,MOUNT)
    source=global_role_archive_source(volume,st)
    runtime_ro=tuple({Path(sys.prefix).resolve(),Path("/usr").resolve(),Path(__file__).resolve().parent,Path("/proc").resolve()})
    guard=restrict_staging(root,MOUNT,runtime_ro=runtime_ro)
    dest=root/"archives";dest.mkdir(mode=0o700)
    receipts={}
    for role in ROLES:
        spec=st.resolve(role)
        print("FIXTURE_ADAPTER_OPEN="+role,flush=True)
        body=source.get_object(Bucket=BUCKET,Key=spec.adapter.s3_key)["Body"]
        try:
            print("FIXTURE_ADAPTER_COPY="+role,flush=True)
            receipts[role]=copy_adapter(body,dest/(role+".tar.gz"),spec.adapter.bytes,spec.adapter.sha256,datetime.now(timezone.utc)+timedelta(seconds=30))
        finally:body.close()
        print("FIXTURE_ADAPTER_VERIFIED="+role,flush=True)
    done={"guard":guard,"adapters":receipts}
    path=root/"stage_receipt.json";path.write_bytes(canonical(done))
    with path.open("rb") as f:os.fsync(f.fileno())
    assert json.loads(path.read_bytes())==done
    print("PASS: exact mount-source opening, guarded archive copy/readback and staging receipt fsync",flush=True)
def diagnostic_fixture():
    import anvil_posthoc_eval_gateway_20261226 as gw
    evidence={'phase':'base_stage','bytes':123,'files':2,'seconds':1.5,'receipt_ref':'sha256:'+'a'*64}
    diag={'role':'planner','step':'archive_open','exception':'PermissionError','errno':13,'detail':None,'archive_sha256':'b'*64,'expected_bytes':123}
    lines=['ANVIL_EVAL_STAGE_EVIDENCE='+json.dumps(evidence),'ANVIL_EVAL_STAGE=adapter_planner_open','ANVIL_EVAL_ADAPTER_FAILURE='+json.dumps(diag),'ANVIL_EVAL_EXCEPTION=PermissionError','ANVIL_EVAL_EXCEPTION=RuntimeError','raw secret not retained']
    class FailedProcess:
        stdout=io.BytesIO(('\n'.join(lines)+'\n').encode())
        def wait(self,timeout):return 1
        def poll(self):return 1
    g=gw.Gateway.__new__(gw.Gateway);g.root=Path('/fixture');g.scripts=Path('/fixture');g.deadline=datetime.now(timezone.utc)+timedelta(minutes=1)
    g.popen=lambda *a,**k:FailedProcess();g.lock=threading.Lock();g.state='running';g.rows=[];g.failure=None;g.result=None;g.stage='gateway_ready';g.adapter_failure=None;g.cuda_diagnostic=None;g.worker_exception_detail=None;g.stage_evidence=[]
    g._run();status=g.status()
    assert status['failure']=='PermissionError' and status['stage']=='adapter_planner_open' and status['adapter_failure']==diag and status['stage_evidence']==[evidence]
    assert 'raw secret' not in json.dumps(status)
    print('PASS: first exact per-role archive errno and prior staging receipt preserved, generic wrapper cannot overwrite')
    cuda={"step":"cuda_device_count","exception":"PermissionError","errno":13,"path":"/dev/nvidia-uvm","observed":{"torch_version":"2.8.0+cu128","compiled_cuda":"12.8"},"hints":["permission denied"]}
    lines=['ANVIL_EVAL_STAGE=inference_preflight_cuda','ANVIL_EVAL_CUDA_DIAGNOSTIC='+json.dumps(cuda),'ANVIL_EVAL_EXCEPTION=PermissionError','ANVIL_EVAL_EXCEPTION=RuntimeError']
    FailedProcess.stdout=io.BytesIO(('\n'.join(lines)+'\n').encode())
    g.state='running';g.failure=None;g.adapter_failure=None;g.cuda_diagnostic=None;g.worker_exception_detail=None;g.stage_evidence=[]
    g._run();status=g.status()
    assert status['failure']=='PermissionError' and status['stage']=='inference_preflight_cuda' and status['cuda_diagnostic']==cuda
    print('PASS: exact CUDA call, errno, path, observations survive gateway failure wrapper')
    detail={"exception":"TypeError","code":"unsupported_operand_types","errno":None,"frames":[{"file":"anvil_posthoc_eval_entry_20261226.py","line":27,"function":"infer_child"}]}
    lines=['ANVIL_EVAL_STAGE=inference_child_start','ANVIL_EVAL_WORKER_EXCEPTION_DETAIL='+json.dumps(detail),'ANVIL_EVAL_EXCEPTION=TypeError','ANVIL_EVAL_WORKER_EXCEPTION_DETAIL='+json.dumps({**detail,"exception":"RuntimeError","code":None}),'ANVIL_EVAL_EXCEPTION=RuntimeError']
    FailedProcess.stdout=io.BytesIO(('\n'.join(lines)+'\n').encode())
    g.state='running';g.failure=None;g.worker_exception_detail=None
    g._run();status=g.status()
    assert status['failure']=='TypeError' and status['worker_exception_detail']==detail
    print('PASS: exact first sanitized worker source frame survives generic wrapper')

def parent():
    diagnostic_fixture()
    assert os.path.ismount(MOUNT),"/dev/shm must be a distinct mount"
    fixture=MOUNT/"hephaestus"
    if fixture.exists():raise PermissionError("fixture path already exists")
    try:
        for role,spec in specs().items():
            p=fixture/"runtime-models"/"role-mastery-v1"/role/("selected-adapter-"+spec.adapter.sha256[:24]+".tar.gz")
            p.parent.mkdir(parents=True,exist_ok=False);p.write_bytes(("archive:"+role).encode())
        with tempfile.TemporaryDirectory() as root:
            subprocess.run([sys.executable,__file__,"--child",str(root)],check=True)
            receipt=json.loads((Path(root)/"stage_receipt.json").read_bytes());assert set(receipt["adapters"])==set(ROLES)
    finally:shutil.rmtree(fixture)
if __name__=="__main__":
    if len(sys.argv)>1:child(sys.argv[2])
    else:parent()
