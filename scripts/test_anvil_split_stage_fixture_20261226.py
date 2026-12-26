"""Actual pinned cache-copy inner helper exercised under Landlock with tiny data.
No real model, no provider, no training."""
import hashlib,json,os,subprocess,sys,tempfile
from pathlib import Path
from datetime import datetime,timezone,timedelta
from types import SimpleNamespace
from anvil_landlock_base_stage_20261226 import guarded_stager
from anvil_landlock_staging_20261226 import restrict_staging
ROOT=Path(__file__).resolve().parent
def init():
    staged=guarded_stager(ROOT/"anvil_ctde_sequential_stage.py")
    return staged.__globals__["_copy_cached_population"],staged.__globals__["PRIORITY_DIR"]
def parent():
    copy,prefix=init()
    with tempfile.TemporaryDirectory() as root:
        base=Path(root);source=base/"source";scratch=base/"scratch"
        source.mkdir(mode=0o700);scratch.mkdir(mode=0o700)
        h=json.dumps({"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}).encode()
        files={"model-00001-of-00001.safetensors":len(h).to_bytes(8,"little")+h+b"\x00\x00\x00\x00",
               "model.safetensors.index.json":json.dumps({"weight_map":{"w":"model-00001-of-00001.safetensors"}}).encode()}
        target=source/prefix/"models--fixture--model"/"snapshots"/("a"*40);target.mkdir(parents=True)
        for k,v in files.items():(target/k).write_bytes(v)
        manifest={"diagnosis":{"model_id":"fixture/model","revision":"a"*40,"files":{k:{"bytes":len(v),"sha256":hashlib.sha256(v).hexdigest()} for k,v in files.items()}}}
        (base/"manifest.json").write_text(json.dumps(manifest))
        subprocess.run([sys.executable,__file__,"--child",str(base)],check=True)
        for k,v in files.items():assert (target/k).read_bytes()==v
    print("PASS: actual pinned cache copy+index validation under metadata-denied Landlock staging")
def child(root):
    root=Path(root);manifest=json.loads((root/"manifest.json").read_bytes());copy,_=init()
    # Python runtime and checked repository scripts are read-only allowlisted.
    rpaths={Path(sys.prefix).resolve(),Path("/usr").resolve(),ROOT,Path("/proc").resolve()}
    # Avoid redundant nested rules. All disjoint from scratch/source fixture.
    restrict_staging(root/"scratch",root/"source",runtime_ro=tuple(sorted(rpaths)),require_mount=False)
    total=sum(x["bytes"] for x in manifest["diagnosis"]["files"].values())
    result=copy(manifest,root/"scratch"/"cache",volume=SimpleNamespace(mount_path=root/"source"),
       deadline=datetime.now(timezone.utc)+timedelta(seconds=30),progress=lambda **_:None,workers=2,
       expected_bytes=total,expected_files=2)
    assert result["source_sha256_verified_during_copy"] and result["local_index_verified"]
    for p in (root/"scratch"/"cache").rglob("*"):
        if p.is_file():assert p.stat().st_mode&0o777==0o400
if __name__=="__main__":
    if len(sys.argv)>1:child(sys.argv[2])
    else:parent()
