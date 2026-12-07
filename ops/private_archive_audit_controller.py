"""Single bounded CPU archive audit. No GPU, no source modification."""
import json,os,sys,time,hashlib
from pathlib import Path
import verified_artifact_admission_probe as p
p.prefix="private-archive-audit-"+p.tag
p.names={p.prefix+"-cpu"}
def watchdog():
    deadline=time.monotonic()+7*60
    while time.monotonic()<deadline:
        try:
            if any(j["name"]=="validate (controller)" and j["status"]=="completed" for j in p.jobs()):break
        except Exception:pass
        time.sleep(8)
    ok=p.clean()
    print("WATCHDOG_CONFIRMED_ABSENT="+str(ok).lower(),flush=True)
    return 0 if ok else 1
def controller():
    attempted=False; failed=True
    try:
        vs=p.all_items("global-volumes","globalVolumes")
        if len(vs)!=1 or p.owned():raise RuntimeError("scope_mismatch")
        for _ in range(12):
            if any(j["name"]=="validate (watchdog)" and j["status"]=="in_progress" for j in p.jobs()):break
            time.sleep(5)
        else:raise RuntimeError("watchdog_not_ready")
        cat=p.call("GET","catalog/cpus?include=AVAILABILITY&product=POD&vcpuCount=2")
        opts=[c for c in cat["cpus"] if c.get("availability") in ("LOW","MEDIUM","HIGH") and c["vcpu"]["min"]<=2<=c["vcpu"]["max"] and c.get("dataCenters") and c["id"].lower().startswith(("cpu3c","cpu3g","cpu5c"))]
        if not opts:raise RuntimeError("cpu_unavailable")
        cpu=sorted(opts,key=lambda c:({"HIGH":0,"MEDIUM":1,"LOW":2}[c["availability"]],c["id"]))[0]
        vid=vs[0]["id"]
        attempted=True
        pid=p.ready({"cloud":"SECURE","name":p.prefix+"-cpu","cpu":{"id":cpu["id"],"vcpuCount":2},"image":"python:3.11-slim","disk":10,"mounts":{"global":[{"volumeId":vid,"path":p.mount}]},"entrypoint":[],"cmd":["sh","-c","sleep 480"]},vid,"CPU")
        p.check_mount(pid)
        source=Path("ops/verified_profile_archive.py").read_text()
        writer="import pathlib,sys,hashlib; p=pathlib.Path('/tmp/archive-audit.py'); p.write_text(sys.argv[1]); print(hashlib.sha256(p.read_bytes()).hexdigest())"
        if p.exec_in(pid,["python","-c",writer,source])!=hashlib.sha256(source.encode()).hexdigest():raise RuntimeError("worker_hash")
        out=p.exec_in(pid,["python","/tmp/archive-audit.py",p.mount+"/validation","e826210fe576b6e9354a3703370fd0b2da8e2d48283e19aed853483f402cd690",p.mount+"/validation/"+p.prefix])
        receipt=json.loads(out)
        if set(receipt)!={"verified","cells","updates","archive_sha256","profile_sha256","audit_sha256"} or receipt["verified"] is not True:raise RuntimeError("receipt_scope")
        import re
        if not all(re.fullmatch("[a-f0-9]{64}",receipt[k]) for k in ("archive_sha256","profile_sha256","audit_sha256")) or receipt["cells"]!=9 or receipt["updates"]!=27:raise RuntimeError("receipt_invalid")
        print("PRIVATE_ARCHIVE_AUDIT="+json.dumps(receipt),flush=True)
        failed=False
    except Exception as e:
        print("AUDIT_CONTROLLER_FAILURE="+type(e).__name__,flush=True)
        if isinstance(e,RuntimeError) and str(e).replace("_","").isalnum():print("REASON="+str(e),flush=True)
    finally:
        ok=p.clean() if attempted else not p.owned()
        print("CPU_TERMINATED_AND_ABSENT="+str(ok).lower(),flush=True)
    return 1 if failed or not ok else 0
if __name__=="__main__":sys.exit(watchdog() if os.environ["ROLE"]=="watchdog" else controller())
