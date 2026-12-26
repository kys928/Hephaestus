"""Future capability-only Landlock staging diagnostic, no provider activation.
Reuses existing gateway result contract. Actual Global is never write-probed.
"""
import argparse,json,os,subprocess,sys,time,errno
from pathlib import Path
from datetime import datetime,timezone
from hashlib import sha256
from anvil_landlock_staging_20261226 import restrict_staging,abi_version

GLOBAL=Path("/workspace-global")
def canonical(x):return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()
def child(root):
    root=Path(root);source=root/"fixture-source";scratch=root/"staging"
    # Allow actual existing Global only for reads; all attempted mutations
    # target isolated local fixture, never Global or retained evidence.
    runtime_ro=(source,)
    steps=[]
    try:
        version=abi_version();steps.append({"step":"landlock_abi","abi":version})
        result=restrict_staging(scratch,GLOBAL,runtime_ro=runtime_ro,require_mount=True)
        steps.append({"step":"kernel_guard_installed",**result})
        fixture=source/"fixture";q=scratch/"fresh"
        if fixture.read_text()!="isolated test fixture":raise RuntimeError("fixture identity")
        q.write_text("local scratch write works")
        checks={}
        operations={
          "fixture_content_write":lambda:fixture.write_text("bad"),
          "fixture_truncate":lambda:os.truncate(fixture,0),
          "fixture_chmod":lambda:os.chmod(fixture,0o777),
          "fixture_xattr":lambda:os.setxattr(fixture,b"user.guard",b"bad"),
          "fixture_hardlink":lambda:os.link(fixture,scratch/"link"),
        }
        os.symlink(fixture,scratch/"escape")
        operations["fixture_symlink_escape"]=lambda:(scratch/"escape").write_text("bad")
        for label,fn in operations.items():
            try:fn()
            except OSError as e:
                if e.errno not in (errno.EPERM,errno.EACCES,errno.EXDEV):raise
                checks[label]=e.errno
            else:raise PermissionError(label+" unexpectedly permitted")
        steps.append({"step":"fixture_kernel_denials","checks":checks,"passed":True})
        # The Global rule is installed; no source files are opened and no
        # write attempts are made. It is not a provider-level read-only mount.
        print(json.dumps({"steps":steps,"read_only_global_supported":True,"global_write_attempted":False}),flush=True)
    except Exception as e:
        steps.append({"step":"guard_failed","exception":type(e).__name__,"errno":getattr(e,"errno",None)})
        print(json.dumps({"steps":steps,"read_only_global_supported":False,"global_write_attempted":False}),flush=True)

def run(root,deadline):
    if deadline.tzinfo is None or deadline<=datetime.now(timezone.utc):raise PermissionError("expired lease")
    root=Path(root)
    if root.resolve()!=root or root.stat().st_mode&0o077:raise PermissionError("private scratch")
    evidence=root/"evidence";evidence.mkdir(mode=0o700,exist_ok=False)
    source=root/"fixture-source";source.mkdir(mode=0o700)
    fixture=source/"fixture";fixture.write_text("isolated test fixture")
    before=(fixture.read_bytes(),fixture.stat().st_mode,fixture.stat().st_mtime_ns)
    (root/"staging").mkdir(mode=0o700)
    time_budget=(deadline-datetime.now(timezone.utc)).total_seconds()
    if time_budget<30:raise TimeoutError("insufficient remaining capability lease")
    p=subprocess.run([sys.executable,str(Path(__file__).resolve()),"--child","--root",str(root)],capture_output=True,timeout=min(20,time_budget-10))
    if p.returncode!=0:
        probe={"steps":[{"step":"guard_child_exit","exit_code":p.returncode}],"read_only_global_supported":False,"global_write_attempted":False}
    else:probe=json.loads(p.stdout)
    after=(fixture.read_bytes(),fixture.stat().st_mode,fixture.stat().st_mtime_ns)
    if before!=after:probe["read_only_global_supported"]=False;probe["steps"].append({"step":"fixture_readback_mismatch"})
    result={"schema":"anvil.capability-smoke.v1","purpose":"read_only_mount_capability",
      "mechanism":"landlock_abi3_plus_seccomp_staging_only","model_loaded":False,"inference_executed":False,"training_executed":False,**probe}
    data=canonical(result)
    with (evidence/"result.json").open("xb") as f:f.write(data);f.flush();os.fsync(f.fileno())
    if (evidence/"result.json").read_bytes()!=data:raise RuntimeError("diagnostic custody")
    print("ANVIL_EVAL_RESULT="+sha256(data).hexdigest(),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",required=True);p.add_argument("--deadline");p.add_argument("--child",action="store_true");x=p.parse_args()
    if x.child:child(x.root)
    else:run(x.root,datetime.fromisoformat(x.deadline))
