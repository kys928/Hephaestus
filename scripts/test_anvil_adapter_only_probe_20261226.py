"""Actual mount-relative adapter-only probe fixture with role-specific failures."""
from pathlib import Path
from types import SimpleNamespace
from hashlib import sha256
from datetime import datetime,timezone,timedelta
import os,json,sys,tempfile,subprocess,shutil
from hephaestus.schemas.anvil_ctde import ROLES
from hephaestus.providers.runpod.global_volume import GlobalVolumeConfig,global_role_archive_source
from anvil_landlock_staging_20261226 import restrict_staging
from anvil_posthoc_eval_entry_20261226 import probe_one,GLOBAL_ID
MOUNT=Path("/dev/shm")
def specs():
    return {role:SimpleNamespace(adapter=SimpleNamespace(s3_key="fixture/"+role,sha256=sha256(("archive:"+role).encode()).hexdigest(),bytes=len(("archive:"+role).encode()))) for role in ROLES}
def stack():
    rows=specs();return SimpleNamespace(resolve=lambda role:rows[role])
def child(root):
    root=Path(root);st=stack();source=global_role_archive_source(GlobalVolumeConfig(GLOBAL_ID,MOUNT),st)
    ro=tuple({Path(sys.prefix).resolve(),Path("/usr").resolve(),Path(__file__).resolve().parent,Path("/proc").resolve()})
    restrict_staging(root,MOUNT,runtime_ro=ro)
    rows=[probe_one(source,root,r,st.resolve(r),datetime.now(timezone.utc)+timedelta(seconds=30)) for r in ROLES]
    by={x["role"]:x for x in rows}
    assert by["judge"]["verified"] and by["evaluator"]["verified"] and by["controller"]["verified"]
    assert by["diagnosis"]["step"]=="archive_open" and by["diagnosis"]["exception"]=="FileNotFoundError" and by["diagnosis"]["errno"]==2
    assert by["planner"]["step"]=="source_hash_mismatch" and by["planner"]["actual_sha256"]!=by["planner"]["expected_sha256"]
    print("ADAPTER_PROBE_FIXTURE="+json.dumps(rows))
    print("PASS: actual mount-relative exact archive hash, missing-role errno and mismatch-role receipt; all remaining roles retained")
def parent():
    assert os.path.ismount(MOUNT)
    fixture=MOUNT/"hephaestus"
    if fixture.exists():raise PermissionError("fixture path exists")
    try:
        for role,spec in specs().items():
            if role=="diagnosis":continue
            p=fixture/"runtime-models"/"role-mastery-v1"/role/("selected-adapter-"+spec.adapter.sha256[:24]+".tar.gz")
            p.parent.mkdir(parents=True,exist_ok=False)
            raw=("archive:"+role).encode()
            if role=="planner":raw=b"X"+raw[1:]
            p.write_bytes(raw)
        with tempfile.TemporaryDirectory() as root:
            subprocess.run([sys.executable,__file__,"--child",str(root)],check=True)
    finally:shutil.rmtree(fixture)
if __name__=="__main__":
    if len(sys.argv)>1:child(sys.argv[2])
    else:parent()
