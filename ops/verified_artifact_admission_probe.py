"""Bounded generic controller integration probe using already-published release artifacts."""
import base64,datetime,hashlib,json,os,re,time,sys
from pathlib import Path
from urllib.parse import quote
import requests
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from verified_artifact_admission import canonical, gate, progress_state, cleanup, self_test, MAX_AGE, admit_then_allocate

tag=os.environ["GITHUB_RUN_ID"]+"-"+os.environ["GITHUB_RUN_ATTEMPT"]
prefix="verified-cache-admission-"+tag
names={prefix+"-cpu",prefix+"-gpu"}
mount="/workspace-global"
publication="cache-qualification-47536852088-1"
root=mount+"/validation/"+publication
expected_sha="2159bb91b018c8e70500cc8ed6e3f910cb38fcc6d29032a2a17ad2bf77954cc8"
s=requests.Session()
s.headers.update({"Authorization":"Bearer "+os.environ["RUNPOD_API_KEY"]})
start=time.monotonic()
def call(method,path,body=None,timeout=25):
    r=s.request(method,"https://api.runpod.io/v2/"+path,json=body,timeout=(8,timeout),allow_redirects=False)
    if not 200<=r.status_code<300:raise RuntimeError("provider_http_"+str(r.status_code))
    return r.json() if r.content else None
def all_items(path,key):
    items=[]; cursor=None
    for _ in range(30):
        data=call("GET",path+"?limit=1000"+("&cursor="+quote(cursor,safe="") if cursor else ""))
        items.extend(data[key])
        if not data["pagination"]["hasNextPage"]:return items
        cursor=data["pagination"]["nextCursor"]
    raise RuntimeError("pagination_limit")
def owned(only=None):
    return [p for p in all_items("pods","pods") if p.get("name") in ({only} if only else names)]
def delete(p):
    try:call("DELETE","pods/"+quote(p["id"],safe=""))
    except RuntimeError as e:
        if str(e)!="provider_http_404":raise
def clean(only=None):
    return cleanup(delete,lambda:owned(only))
def jobs():
    url="https://api.github.com/repos/"+os.environ["GITHUB_REPOSITORY"]+"/actions/runs/"+os.environ["GITHUB_RUN_ID"]+"/jobs"
    r=requests.get(url,headers={"Authorization":"Bearer "+os.environ["GH_TOKEN"]},timeout=12)
    r.raise_for_status()
    return r.json()["jobs"]
def watchdog():
    deadline=time.monotonic()+18*60
    while time.monotonic()<deadline:
        try:
            if any(j["name"]=="validate (controller)" and j["status"]=="completed" for j in jobs()):break
        except Exception:pass
        time.sleep(10)
    ok=clean()
    print("WATCHDOG_CONFIRMED_ABSENT="+str(ok).lower(),flush=True)
    return 0 if ok else 1

def exec_in(pid,command):
    until=time.monotonic()+60
    while True:
        try:
            r=call("POST","pods/"+pid+"/exec",{"command":command,"timeoutSeconds":25},timeout=35)
            break
        except RuntimeError as e:
            if str(e) not in ("provider_http_409","provider_http_503") or time.monotonic()>=until:raise
            time.sleep(5)
    if r.get("timedOut") or r.get("truncated") or r.get("exitCode")!=0:raise RuntimeError("worker_exec_failed")
    return r["stdout"].strip()
def ready(body,volume_id,kind):
    pod=call("POST","pods",body)
    pid=quote(pod["id"],safe="")
    print(kind+"_CREATED=true",flush=True)
    deadline=min(start+16*60,time.monotonic()+180)
    while time.monotonic()<deadline:
        pod=call("GET","pods/"+pid)
        if pod.get("status")=="RUNNING":break
        time.sleep(5)
    else:raise RuntimeError("startup_timeout")
    if not any(x.get("volumeId")==volume_id and x.get("path")==mount for x in pod.get("mounts",{}).get("global",[])):
        raise RuntimeError("mount_identity_mismatch")
    if kind=="GPU" and pod.get("gpu",{}).get("id")!="NVIDIA L40S":raise RuntimeError("wrong_GPU")
    if kind=="CPU" and (pod.get("gpu") or not pod.get("cpu")):raise RuntimeError("wrong_CPU")
    print(kind+"_HOURLY_QUOTE="+str(float(pod["cost"])),flush=True)
    return pid
def install(pid):
    source=Path("ops/verified_artifact_cache_worker.py").read_text()
    chunks=[source[i:i+2000] for i in range(0,len(source),2000)]
    writer="import pathlib,sys,hashlib; p=pathlib.Path('/tmp/cache-worker.py'); p.write_text(''.join(sys.argv[1:])); print(hashlib.sha256(p.read_bytes()).hexdigest())"
    actual=exec_in(pid,["python","-c",writer,*chunks])
    if actual!=hashlib.sha256(source.encode()).hexdigest():raise RuntimeError("worker_identity_mismatch")
def check_mount(pid):
    code="import sys,pathlib; assert any(l.split()[4]==sys.argv[1] for l in pathlib.Path('/proc/self/mountinfo').read_text().splitlines()); print('mounted')"
    if exec_in(pid,["python","-c",code,mount])!="mounted":raise RuntimeError("mount_not_present")
def check_manifest(pid):
    code="import sys,pathlib,hashlib,json; p=pathlib.Path(sys.argv[1]); b=p.read_bytes(); assert hashlib.sha256(b).hexdigest()==sys.argv[2]; m=json.loads(b); assert m['status']=='ready' and len(m['artifacts'])==3; assert all((p.parent/a['filename']).stat().st_size==a['size'] for a in m['artifacts']); print(json.dumps({'count':len(m['artifacts']),'bytes':sum(a['size'] for a in m['artifacts'])}))"
    proof=json.loads(exec_in(pid,["python","-c",code,root+"/manifest.json",expected_sha]))
    if proof!={"count":3,"bytes":17128071678}:raise RuntimeError("manifest_invalid")
def launch(pid,args):
    code="import os,subprocess,sys; e=dict(os.environ); e.pop('HF_TOKEN',None); f=open('/tmp/cache-verification.log','wb'); subprocess.Popen(['timeout','--kill-after=20s','7m','python','-u','/tmp/cache-worker.py',*sys.argv[1:]],env=e,stdout=f,stderr=f,stdin=subprocess.DEVNULL,start_new_session=True); print('started')"
    if exec_in(pid,["python","-c",code,*args])!="started":raise RuntimeError("launch_failed")
def poll(pid,phase):
    deadline=min(start+16*60,time.monotonic()+7*60)
    last=time.monotonic(); previous=None; alerted=False
    while time.monotonic()<deadline:
        raw=exec_in(pid,["python","-c","from pathlib import Path; p=Path('/tmp/verified-artifact-cache-status.json'); print(p.read_text() if p.exists() else '{}')"])
        p=json.loads(raw)
        safe={k:p[k] for k in ("state","phase","artifact","bytes_done","bytes_total","failure_type","manifest_sha256","artifact_count") if k in p}
        if safe!=previous:
            print("PROGRESS="+json.dumps(safe,sort_keys=True),flush=True)
            last=time.monotonic();previous=safe;alerted=False
        if p.get("state")=="failed":raise RuntimeError("verification_failed")
        if p.get("state")=="verified":
            if p.get("phase")!=phase or p.get("manifest_sha256")!=expected_sha or p.get("artifact_count")!=3:raise RuntimeError("verification_identity_mismatch")
            return p
        if progress_state(time.monotonic(),deadline,last)=="stall" and not alerted:
            print("STALL_ALERT=true",flush=True);alerted=True
        time.sleep(10)
    raise RuntimeError("absolute_deadline")
def controller():
    attempted=False; failed=True
    try:
        self_test()
        volumes=all_items("global-volumes","globalVolumes")
        if len(volumes)!=1:raise RuntimeError("volume_not_unique")
        volume_id=volumes[0]["id"]
        if owned():raise RuntimeError("duplicate_run_name")
        for _ in range(12):
            guard=[j for j in jobs() if j["name"]=="validate (watchdog)" and j["status"]=="in_progress"]
            if guard and guard[0].get("started_at"):
                age=time.time()-datetime.datetime.fromisoformat(guard[0]["started_at"].replace("Z","+00:00")).timestamp()
                if 0<=age<=120:break
            time.sleep(5)
        else:raise RuntimeError("watchdog_not_ready")
        cpu_catalog=call("GET","catalog/cpus?include=AVAILABILITY&product=POD&vcpuCount=8")
        eligible=[x for x in cpu_catalog["cpus"] if x.get("availability") in ("LOW","MEDIUM","HIGH") and x["vcpu"]["min"]<=8<=x["vcpu"]["max"] and x["id"].lower().startswith(("cpu3c","cpu3g","cpu5c")) and x.get("dataCenters")]
        if not eligible:raise RuntimeError("no_cpu_capacity")
        cpu=sorted(eligible,key=lambda x:({"HIGH":0,"MEDIUM":1,"LOW":2}[x["availability"]],-x["ramGbPerVcpu"],x["id"]))[0]
        common={"cloud":"SECURE","mounts":{"global":[{"volumeId":volume_id,"path":mount}]},"entrypoint":[],"cmd":["sh","-c","sleep 1000"]}
        attempted=True
        pid=ready(dict(common,name=prefix+"-cpu",cpu={"id":cpu["id"],"vcpuCount":8},image="python:3.11-slim",disk=60),volume_id,"CPU")
        check_mount(pid);check_manifest(pid);install(pid)
        launch(pid,["--verify",root,expected_sha])
        poll(pid,"fresh_verify")
        verified_at=time.time()
        print("FRESH_CPU_FULL_REHASH=true",flush=True)
        if not clean(prefix+"-cpu"):raise RuntimeError("cpu_cleanup_unverified")
        print("CPU_ABSENT_BEFORE_GPU=true",flush=True)
        expected={"schema":1,"status":"verified","volume_id":volume_id,"publication_id":publication,"manifest_sha256":expected_sha,"artifact_count":3,"cleanup_verified":True}
        receipt=dict(expected,verified_at_epoch=verified_at)
        # Controller signature authenticates the locally observed provider result
        # within this run. It is not independent scientific approval.
        signer=Ed25519PrivateKey.generate()
        raw=canonical(receipt)
        sig=signer.sign(raw)
        signer.public_key().verify(sig,raw)
        print("ADMISSION_RECEIPT_SHA256="+hashlib.sha256(raw).hexdigest(),flush=True)
        catalog=call("GET","catalog/gpus?include=AVAILABILITY&product=POD&cloud=SECURE&count=1")
        opts=[g for g in catalog["gpus"] if g["id"]=="NVIDIA L40S" and g.get("availability") in ("LOW","MEDIUM","HIGH")]
        if len(opts)!=1:raise RuntimeError("L40S_unavailable")
        if time.monotonic()-start>=8*60:raise RuntimeError("insufficient_remaining_runtime")
        if not any(j["name"]=="validate (watchdog)" and j["status"]=="in_progress" for j in jobs()):raise RuntimeError("watchdog_not_ready")
        def allocate_gpu():
            print("ADMISSION_GATE_PASSED=true",flush=True)
            return ready(dict(common,name=prefix+"-gpu",gpu={"id":"NVIDIA L40S","count":1,"minCudaVersion":"12.8","minRamPerGpu":32,"minVcpuCountPerGpu":4},image="runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404",disk=60),volume_id,"GPU")
        signer.public_key().verify(sig,canonical(receipt))
        pid=admit_then_allocate(receipt,expected,time.time(),allocate_gpu)
        check_mount(pid);check_manifest(pid);install(pid)
        launch(pid,["--copy-verify",root,expected_sha,"/tmp/verified-local-checkpoint"])
        poll(pid,"local_materialization")
        code="import torch; assert torch.cuda.device_count()==1 and 'L40S' in torch.cuda.get_device_name(0) and torch.cuda.is_bf16_supported(); print('cuda_ready')"
        if exec_in(pid,["python","-c",code])!="cuda_ready":raise RuntimeError("gpu_probe_failed")
        # Retain exact receipt and signature privately, not the volume ID in public logs.
        envelope={"receipt":receipt,"signature":base64.b64encode(sig).decode(),"public_key":base64.b64encode(signer.public_key().public_bytes(Encoding.Raw,PublicFormat.Raw)).decode(),"signature_scope":"in_run_controller_authentication_only","local_cache_verified":True}
        encoded=canonical(envelope).decode()
        evidence=mount+"/validation/"+prefix+"/admission.json"
        writer="import sys,pathlib,hashlib; p=pathlib.Path(sys.argv[1]); p.parent.mkdir(parents=True,exist_ok=False); f=p.open('xb'); f.write(sys.argv[2].encode()); f.close(); print(hashlib.sha256(p.read_bytes()).hexdigest())"
        actual=exec_in(pid,["python","-c",writer,evidence,encoded])
        if actual!=hashlib.sha256(encoded.encode()).hexdigest():raise RuntimeError("evidence_readback_failed")
        print("PRIVATE_ADMISSION_EVIDENCE_SHA256="+actual,flush=True)
        print("ACTUAL_GPU_LOCAL_CACHE_VERIFIED=true",flush=True)
        print("ADMISSION_FRESHNESS_TEST_SECONDS="+str(MAX_AGE),flush=True)
        failed=False
    except Exception as e:
        print("CONTROLLER_FAILURE_TYPE="+type(e).__name__,flush=True)
        if isinstance(e,RuntimeError) and re.fullmatch(r"[a-zA-Z0-9_]+",str(e)):print("CONTROLLED_FAILURE="+str(e),flush=True)
    finally:
        ok=clean() if attempted else not owned()
        print("ALL_RUN_PODS_TERMINATED_AND_ABSENT="+str(ok).lower(),flush=True)
        print("CONTROLLER_ELAPSED_SECONDS="+str(round(time.monotonic()-start,3)),flush=True)
    return 1 if failed or not ok else 0
if __name__=="__main__":
    sys.exit(watchdog() if os.environ["ROLE"]=="watchdog" else controller())
