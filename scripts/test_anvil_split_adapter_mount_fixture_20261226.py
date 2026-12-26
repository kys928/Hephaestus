"""Actual mounted archive-source plus staging guard reproduction fixture.
No real adapter weights, no RunPod access, no model load."""
from pathlib import Path
from types import SimpleNamespace
from hashlib import sha256
from datetime import datetime,timezone,timedelta
import os,json,sys,tempfile,subprocess,shutil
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
def parent():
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
