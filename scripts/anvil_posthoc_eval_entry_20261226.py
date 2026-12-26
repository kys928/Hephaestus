"""Capability-only probe: no ML imports, no model files, no Global writes."""
import argparse,json,os,platform,subprocess,sys,stat
from pathlib import Path
from datetime import datetime,timezone
from hashlib import sha256
GLOBAL=Path("/workspace-global")
def canonical(x):return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()
def classify(raw):
    t=raw.decode("utf-8",errors="replace").lower()
    for mark,label in (("operation not permitted","operation_not_permitted"),("permission denied","permission_denied"),("not found","command_not_found"),("not a mount point","not_mountpoint"),("invalid argument","invalid_argument"),("read-only file system","read_only_filesystem")):
        if mark in t:return label
    return "nonzero_unclassified"
def invoke(name,cmd,*,timeout=12):
    try:
        p=subprocess.run(cmd,capture_output=True,timeout=timeout,check=False)
        return {"step":name,"exit_code":p.returncode,"reason":None if p.returncode==0 else classify(p.stderr)},p.stdout
    except (OSError,subprocess.TimeoutExpired) as e:
        return {"step":name,"exit_code":None,"reason":type(e).__name__},b""
def check_ro(p):
    opts=[]
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        bits=line.split()
        if len(bits)>6 and bits[4]==str(p):opts=bits[5].split(",")
    return {"readonly":bool(os.statvfs(p).f_flag & os.ST_RDONLY),"mountinfo_readonly":"ro" in opts}
def inside(root):
    steps=[]
    def run(name,cmd):
        row,_=invoke(name,cmd);steps.append(row);return row["exit_code"]==0
    a=root/"scratch-source";b=root/"scratch-bind";c=root/"global-bind"
    for p in (a,b,c):p.mkdir(mode=0o700,exist_ok=False)
    (a/"fixture").write_text("local scratch only")
    if run("local_bind",["mount","--bind",str(a),str(b)]) and run("local_remount_ro",["mount","-o","remount,bind,ro",str(b)]):
        steps.append({"step":"local_ro_flags",**check_ro(b)})
    else:
        print(json.dumps(steps),flush=True);return
    if not steps[-1]["readonly"] or not steps[-1]["mountinfo_readonly"]:
        print(json.dumps(steps),flush=True);return
    steps.append({"step":"global_source_mount_exists","is_mount":os.path.ismount(GLOBAL)})
    if steps[-1]["is_mount"] and run("global_bind",["mount","--bind",str(GLOBAL),str(c)]) and run("global_remount_ro",["mount","-o","remount,bind,ro",str(c)]):
        st=os.stat(GLOBAL);target=os.stat(c)
        steps.append({"step":"global_ro_flags",**check_ro(c),"same_device_inode":(st.st_dev,st.st_ino)==(target.st_dev,target.st_ino)})
    print(json.dumps(steps),flush=True)
def run(root,deadline):
    if deadline.tzinfo is None or deadline<=datetime.now(timezone.utc):raise PermissionError("expired capability lease")
    root=Path(root)
    if root.resolve()!=root or root.stat().st_mode&0o077:raise PermissionError("private scratch required")
    evidence=root/"evidence";evidence.mkdir(mode=0o700,exist_ok=False)
    caps={k:v.strip() for line in Path("/proc/self/status").read_text().splitlines() if ":" in line for k,v in [line.split(":",1)] if k in ("CapEff","CapBnd","NoNewPrivs","Seccomp")}
    remaining=(deadline-datetime.now(timezone.utc)).total_seconds()
    if remaining<75:raise TimeoutError("insufficient test/retention lease")
    step,stdout=invoke("private_mount_namespace",["unshare","--mount","--propagation","private",sys.executable,str(Path(__file__).resolve()),"--inside","--root",str(root)],timeout=min(65,remaining-10))
    steps=[step]
    if step["exit_code"]==0:
        try:steps.extend(json.loads(stdout))
        except (ValueError,TypeError):steps.append({"step":"inner_receipt","exit_code":None,"reason":"invalid_json"})
    global_step=next((x for x in steps if x.get("step")=="global_ro_flags"),{})
    result={"schema":"anvil.capability-smoke.v1","purpose":"read_only_mount_capability","uid":os.getuid(),"kernel":platform.release(),"process_capabilities":caps,"steps":steps,
        "read_only_global_supported":global_step.get("readonly") is True and global_step.get("mountinfo_readonly") is True and global_step.get("same_device_inode") is True,
        "model_loaded":False,"inference_executed":False,"training_executed":False,"global_write_attempted":False}
    raw=canonical(result)
    with (evidence/"result.json").open("xb") as f:f.write(raw);f.flush();os.fsync(f.fileno())
    if (evidence/"result.json").read_bytes()!=raw:raise RuntimeError("local diagnostic readback differs")
    print("ANVIL_EVAL_RESULT="+sha256(raw).hexdigest(),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",required=True);p.add_argument("--deadline");p.add_argument("--inside",action="store_true");x=p.parse_args()
    if x.inside:inside(Path(x.root))
    else:
        try:run(x.root,datetime.fromisoformat(x.deadline))
        except Exception as e:
            print("ANVIL_EVAL_EXCEPTION="+type(e).__name__,flush=True);raise SystemExit(1) from None
