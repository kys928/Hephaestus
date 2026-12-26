"""Fixed five-archive diagnostic. No model/base/checkpoint loading or training.
Reads only certified adapter archives from Global under Landlock; private tiny
scratch copies are solely for hash readback and are destroyed with the Pod."""
import argparse,json,os,subprocess,sys,threading,stat
from pathlib import Path
from datetime import datetime,timezone
from hashlib import sha256
from anvil_landlock_staging_20261226 import restrict_staging
from hephaestus.providers.runpod.global_volume import GlobalVolumeConfig,global_role_archive_source
from hephaestus.production.original_cuda_identity import verified_original_roles,registry_digest
from hephaestus.schemas.anvil_ctde import ROLES
GLOBAL_ID="cmw51pjsk000007l9a0mv1jga"
GLOBAL_MOUNT=Path("/workspace-global")
REGISTRY_REF="sha256:b48e3bb7cdc7f397cbdfb99384786c0d4b9c81e5ef0d404df6575f5a34a01b7d"
def canonical(x):return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()
def remaining(deadline):return (deadline-datetime.now(timezone.utc)).total_seconds()
def probe_one(source,dest,role,spec,deadline,progress=lambda *_:None):
    expected=spec.adapter.sha256;count=spec.adapter.bytes
    receipt={"role":role,"path":"hephaestus/runtime-models/role-mastery-v1/"+role+"/selected-adapter-"+expected[:24]+".tar.gz",
        "expected_bytes":count,"expected_sha256":expected,"actual_bytes":0,"actual_sha256":None,"local_readback_sha256":None,
        "verified":False,"step":"archive_open","exception":None,"errno":None}
    stream=None;h=sha256();n=0;complete=False
    try:
        if remaining(deadline)<=0:raise TimeoutError("probe deadline")
        progress(role,"archive_open")
        stream=source.get_object(Bucket=GLOBAL_ID,Key=spec.adapter.s3_key)["Body"]
        receipt["step"]="archive_copy_hash"
        progress(role,"archive_copy_hash")
        path=dest/(role+".tar.gz")
        with os.fdopen(os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o400),"wb") as out:
            while n<=count:
                if remaining(deadline)<=0:raise TimeoutError("probe deadline")
                piece=stream.read(min(1<<20,count+1-n))
                if not piece:complete=True;break
                n+=len(piece);h.update(piece);out.write(piece)
            out.flush();os.fsync(out.fileno())
        receipt.update(actual_bytes=n,actual_sha256=h.hexdigest() if complete else None)
        if not complete or n!=count:receipt["step"]="length_mismatch";return receipt
        if h.hexdigest()!=expected:receipt["step"]="source_hash_mismatch";return receipt
        if path.stat().st_mode&0o777!=0o400:receipt["step"]="local_mode_mismatch";return receipt
        receipt["step"]="local_readback"
        progress(role,"local_readback")
        readback=sha256()
        with path.open("rb") as f:
            for piece in iter(lambda:f.read(1<<20),b""):
                if remaining(deadline)<=0:raise TimeoutError("probe deadline")
                readback.update(piece)
        receipt["local_readback_sha256"]=readback.hexdigest()
        if readback.hexdigest()!=expected:receipt["step"]="local_readback_mismatch";return receipt
        receipt.update(verified=True,step="verified");return receipt
    except Exception as e:
        receipt.update(exception=type(e).__name__,errno=getattr(e,"errno",None),actual_bytes=n,actual_sha256=h.hexdigest() if complete else None)
        return receipt
    finally:
        if stream is not None:stream.close()

def child(root,deadline):
    if registry_digest()!=REGISTRY_REF:raise PermissionError("registry identity differs")
    stack,_=verified_original_roles(REGISTRY_REF)
    ro=tuple(Path(p).resolve(strict=True) for p in ("/etc","/proc","/sys") if Path(p).exists())
    exe=tuple(Path(p).resolve(strict=True) for p in ("/usr","/opt/anvil-runtime") if Path(p).exists())
    guard=restrict_staging(root,GLOBAL_MOUNT,runtime_ro=ro,runtime_exec=exe)
    print("PROBE_GUARD="+json.dumps(guard),flush=True)
    source=global_role_archive_source(GlobalVolumeConfig(GLOBAL_ID),stack)
    for role in ROLES:
        if remaining(deadline)<=0:break
        row=probe_one(source,root,role,stack.resolve(role),deadline,progress=lambda r,s:print('PROBE_PROGRESS='+json.dumps({'role':r,'step':s}),flush=True))
        print("PROBE_ROLE="+json.dumps(row),flush=True)

def run(root,deadline):
    root=Path(root)
    if root.resolve()!=root or root.stat().st_mode&0o077:raise PermissionError("private scratch required")
    if deadline.tzinfo is None or remaining(deadline)<30:raise PermissionError("short probe lease")
    evidence=root/"evidence";evidence.mkdir(mode=0o700,exist_ok=False)
    scratch=root/"archives";scratch.mkdir(mode=0o700)
    # Deliberately leave at least 20 seconds to retain partial diagnostic packet.
    limit=min(180,max(1,remaining(deadline)-20))
    from datetime import timedelta
    test_deadline=datetime.now(timezone.utc)+timedelta(seconds=limit)
    p=subprocess.Popen([sys.executable,"-u",str(Path(__file__).resolve()),"--child","--root",str(scratch),"--deadline",test_deadline.isoformat()],stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,close_fds=True)
    timer=threading.Timer(limit,p.kill);timer.daemon=True;timer.start()
    guard=None;rows=[];failure=None;last_progress=None
    try:
        for raw in p.stdout:
            line=raw.decode("utf-8",errors="replace").strip()
            if line.startswith("PROBE_GUARD="):guard=json.loads(line.split("=",1)[1])
            elif line.startswith("PROBE_ROLE="):rows.append(json.loads(line.split("=",1)[1]));last_progress=None
            elif line.startswith("PROBE_PROGRESS="):
                row=json.loads(line.split("=",1)[1])
                if row.get("role") in ROLES and row.get("step") in ("archive_open","archive_copy_hash","local_readback"):last_progress=row
            elif line.startswith("PROBE_EXCEPTION="):failure=json.loads(line.split("=",1)[1])
        code=p.wait(timeout=10)
    finally:
        timer.cancel()
        if p.poll() is None:p.kill();p.wait(timeout=10)
    result={"schema":"anvil.capability-smoke.v1","purpose":"read_only_mount_capability",
      "mechanism":"landlock_adapter_inventory_only","read_only_global_supported":bool(guard and guard.get("source_read_only_domain")),
      "model_loaded":False,"inference_executed":False,"training_executed":False,"global_write_attempted":False,
      "steps":[{"step":"guard","receipt":guard,"child_exit":code,"failure":failure,"last_unfinished_role_step":last_progress}]+rows,
      "roles_expected":list(ROLES),"roles_probed":len(rows),"roles_verified":sum(x.get("verified") is True for x in rows)}
    raw=canonical(result)
    with (evidence/"result.json").open("xb") as f:f.write(raw);f.flush();os.fsync(f.fileno())
    if (evidence/"result.json").read_bytes()!=raw:raise RuntimeError("diagnostic custody")
    print("ANVIL_EVAL_RESULT="+sha256(raw).hexdigest(),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",required=True);p.add_argument("--deadline",required=True);p.add_argument("--child",action="store_true");x=p.parse_args();d=datetime.fromisoformat(x.deadline)
    try:
        if x.child:child(Path(x.root),d)
        else:run(x.root,d)
    except Exception as e:
        if x.child:print("PROBE_EXCEPTION="+json.dumps({"exception":type(e).__name__,"errno":getattr(e,"errno",None)}),flush=True)
        else:print("ANVIL_EVAL_EXCEPTION="+type(e).__name__,flush=True)
        raise SystemExit(1) from None
