"""Owner-capped one-shot synthetic parity diagnostic. Separate from all training."""
import base64, datetime, decimal, hashlib, io, json, os, re, sys, time
from pathlib import Path
from urllib.parse import quote, urlsplit
import boto3
from botocore.config import Config
import requests

D=decimal.Decimal
CAP=D("3.00")
MAX_CPU_RATE=D("0.60")
MAX_GPU_RATE=D("2.90")
WATCHDOG_SECONDS=44*60
CONTROLLER_SECONDS=39*60
CPU_SECONDS=8*60
RESERVE=D("0.60")
# Fresh one-shot campaign, with separate reserve; no prior attempt charged to this cap.
PRIOR_ATTEMPT_ALLOWANCE=D("0.00")
assert MAX_GPU_RATE*D(WATCHDOG_SECONDS)/D(3600)+MAX_CPU_RATE*D(CPU_SECONDS)/D(3600)+RESERVE+PRIOR_ATTEMPT_ALLOWANCE < CAP
tag=os.environ["GITHUB_RUN_ID"]+"-"+os.environ["GITHUB_RUN_ATTEMPT"]
prefix="duplex-parity-"+tag
names={prefix+"-cpu",prefix+"-gpu"}
mount="/workspace-global"
publication=mount+"/validation/cache-qualification-47536852088-1"
manifest="2159bb91b018c8e70500cc8ed6e3f910cb38fcc6d29032a2a17ad2bf77954cc8"
payload_sha="4018c66bfda8cddb9310641f538fcbf48431e225d08f74cb88c08a0aa0f13afa"
payload_size=22454
payload_key="isolated-validation/parity-20261214-49256394605/payload.tar.gz"
guard_key="isolated-validation/parity-20261214-49256394605/guard-"+tag+".json"
source_revision="5eaf65760b25b076478166b62a7b84c44bb81124"
api="https://api.runpod.io/v2/"
s=requests.Session()
s.headers.update({"Authorization":"Bearer "+os.environ["RUNPOD_API_KEY"]})
t0=time.monotonic()
def emit(**v):print(json.dumps(v,sort_keys=True,allow_nan=False),flush=True)
def require(cond,reason):
    if not cond:raise RuntimeError(reason)
def usd(x):
    require(not isinstance(x,bool) and x is not None,"unknown_price")
    v=D(str(x));require(v.is_finite() and v>=0,"invalid_price");return v
class RateLimited(RuntimeError):
    def __init__(self,delay):
        super().__init__("provider_http_429");self.delay=delay
def call(method,path,body=None,timeout=20):
    r=s.request(method,api+path,json=body,timeout=(8,timeout),allow_redirects=False)
    if r.status_code==429:
        try:delay=max(10,min(60,int(r.headers.get("Retry-After","15"))))
        except (ValueError,TypeError):delay=15
        raise RateLimited(delay)
    if not 200<=r.status_code<300:raise RuntimeError("provider_http_"+str(r.status_code))
    return r.json() if r.content else None
def all_items(path,key):
    out=[];cursor=None
    for _ in range(30):
        r=call("GET",path+"?limit=1000"+("&cursor="+quote(cursor,safe="") if cursor else ""))
        out.extend(r[key])
        if not r["pagination"]["hasNextPage"]:return out
        cursor=r["pagination"]["nextCursor"];require(bool(cursor),"pagination_cursor_missing")
    raise RuntimeError("pagination_limit")
def owned(only=None):
    return [p for p in all_items("pods","pods") if p.get("name") in ({only} if only else names)]
def cleanup(only=None):
    for _ in range(6):
        try:
            for p in owned(only):
                try:call("DELETE","pods/"+quote(p["id"],safe=""))
                except RuntimeError as e:
                    if str(e)!="provider_http_404":raise
            if not owned(only):return True
        except Exception:pass
        time.sleep(5)
    return False
def jobs():
    url="https://api.github.com/repos/"+os.environ["GITHUB_REPOSITORY"]+"/actions/runs/"+os.environ["GITHUB_RUN_ID"]+"/jobs"
    r=requests.get(url,headers={"Authorization":"Bearer "+os.environ["GH_TOKEN"]},timeout=12,allow_redirects=False)
    r.raise_for_status();return r.json()["jobs"]
def account():
    r=s.post("https://api.runpod.io/graphql",json={"query":"query NativeBudget { myself { clientBalance currentSpendPerHr isAutoPayEnabled } }"},timeout=15,allow_redirects=False)
    r.raise_for_status();a=r.json()
    require(not a.get("errors"),"account_query_failed")
    return a["data"]["myself"]

def guard_state(storage):
    bucket=os.environ["RUNPOD_NETWORK_VOLUME_ID"]
    with storage.get_object(Bucket=bucket,Key=guard_key)["Body"] as f:
        m=json.loads(f.read(2048))
    now=time.time()
    require(m["tag"]==tag and m["payload_sha256"]==payload_sha and m["deadline"]==m["started"]+WATCHDOG_SECONDS,"watchdog_identity_mismatch")
    require(m["abort"] is False and 0<=now-m["heartbeat"]<=45 and now<m["deadline"],"watchdog_stale_or_aborted")
    require(any(j["name"]=="validate (watchdog)" and j["status"]=="in_progress" for j in jobs()),"watchdog_not_running")
    return m

def watchdog():
    require(os.environ["GITHUB_RUN_ATTEMPT"]=="1","rerun_forbidden")
    raw,storage=read_private_payload();del raw
    me=account()
    require(me["isAutoPayEnabled"] is False and usd(me["clientBalance"])>=CAP,"prepaid_budget_unavailable")
    require(not owned(),"duplicate_run")
    guard_start=time.time()
    bucket=os.environ["RUNPOD_NETWORK_VOLUME_ID"]
    abort=False
    def heartbeat():
        marker=json.dumps({"tag":tag,"payload_sha256":payload_sha,"started":guard_start,"deadline":guard_start+WATCHDOG_SECONDS,"heartbeat":time.time(),"abort":abort},sort_keys=True).encode()
        storage.put_object(Bucket=bucket,Key=guard_key,Body=marker,ContentType="application/json")
        with storage.get_object(Bucket=bucket,Key=guard_key)["Body"] as f:
            require(f.read()==marker,"watchdog_readback_failed")
    heartbeat()
    emit(watchdog_ready=True)
    try:
        while time.time()<guard_start+WATCHDOG_SECONDS:
            try:
                if any(j["name"]=="validate (controller)" and j["status"]=="completed" for j in jobs()):break
                pods=owned()
                if len(pods)>1:abort=True
                if pods and not abort:
                    me=account()
                    if me["isAutoPayEnabled"] is not False or usd(me["clientBalance"])<=RESERVE:abort=True
                    p=call("GET","pods/"+quote(pods[0]["id"],safe=""))
                    cap=MAX_CPU_RATE if p.get("name")==prefix+"-cpu" else MAX_GPU_RATE
                    if usd(p["cost"])>cap:abort=True
                heartbeat()
            except Exception:
                abort=True
                try:heartbeat()
                except Exception:pass
            if abort:
                # Remain present until the controller exits; keep cleaning any
                # exact-run Pod created during an in-flight allocation race.
                emit(watchdog_abort=True)
                cleanup()
            time.sleep(12)
    finally:
        abort=True
        try:heartbeat()
        except Exception:pass
        ok=cleanup()
        emit(watchdog_confirmed_absent=ok)
    return 0 if ok else 1
def exec_in(pid,command,deadline,phase="exec"):
    require(time.monotonic()<deadline,"controller_deadline")
    until=min(deadline-35,time.monotonic()+90)
    while True:
        try:
            r=call("POST","pods/"+pid+"/exec",{"command":command,"timeoutSeconds":25},timeout=35)
            break
        except RuntimeError as e:
            delay=e.delay if isinstance(e,RateLimited) else 5
            if str(e) not in ("provider_http_409","provider_http_503","provider_http_429") or time.monotonic()+delay>=until:
                emit(exec_failure_phase=phase,argument_count=len(command),max_argument_bytes=max(len(x.encode()) for x in command),http_status=str(e))
                raise
            if isinstance(e,RateLimited):emit(rate_limit_backoff_seconds=delay,phase=phase)
            time.sleep(delay)
    require(not r.get("timedOut") and not r.get("truncated") and r.get("exitCode")==0,"worker_exec_failed")
    return r["stdout"].strip()
def read_private_payload():
    ep=os.environ["RUNPOD_S3_ENDPOINT_URL"].rstrip("/")
    u=urlsplit(ep)
    require(u.scheme=="https" and re.fullmatch(r"s3api-[a-z0-9-]+[.]runpod[.]io",u.hostname or "") and u.netloc==u.hostname and not u.path and not u.query and not u.fragment,"unexpected_storage_endpoint")
    client=boto3.client("s3",endpoint_url=ep,region_name=os.environ["RUNPOD_DATACENTER_ID"].lower(),aws_access_key_id=os.environ["RUNPOD_S3_ACCESS_KEY_ID"],aws_secret_access_key=os.environ["RUNPOD_S3_SECRET_ACCESS_KEY"],config=Config(signature_version="s3v4",s3={"addressing_style":"path"},connect_timeout=8,read_timeout=20,retries={"max_attempts":0}))
    obj=client.get_object(Bucket=os.environ["RUNPOD_NETWORK_VOLUME_ID"],Key=payload_key)
    require(obj["ContentLength"]==payload_size,"payload_size_mismatch")
    with obj["Body"] as f:raw=f.read(payload_size+1)
    require(len(raw)==payload_size and hashlib.sha256(raw).hexdigest()==payload_sha,"payload_digest_mismatch")
    return raw,client
def stage_private_payload(pid,client,stage,deadline):
    # Scoped GET only, existing approved provider endpoint; URL is sent solely
    # to the isolated CPU worker, never printed, persisted, or committed.
    url=client.generate_presigned_url("get_object",Params={"Bucket":os.environ["RUNPOD_NETWORK_VOLUME_ID"],"Key":payload_key},ExpiresIn=120)
    u=urlsplit(url)
    origin=urlsplit(os.environ["RUNPOD_S3_ENDPOINT_URL"])
    require(u.scheme=="https" and u.netloc==origin.netloc and len(url.encode())<=1900,"invalid_scoped_download")
    loader="""import hashlib,pathlib,sys,urllib.request,urllib.parse
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*a,**kw): return None
try:
    stage=pathlib.Path(sys.argv[1])
    stage.mkdir(mode=0o700,exist_ok=False)
    req=urllib.request.Request(sys.argv[2],headers={'Accept-Encoding':'identity'})
    with urllib.request.build_opener(NoRedirect()).open(req,timeout=15) as f:
        assert f.status==200
        data=f.read(int(sys.argv[3])+1)
    assert len(data)==int(sys.argv[3]) and hashlib.sha256(data).hexdigest()==sys.argv[4]
    p=stage/'payload.tar.gz'
    with p.open('xb') as f:f.write(data)
    assert hashlib.sha256(p.read_bytes()).hexdigest()==sys.argv[4]
    print('staged')
except Exception as e:
    print('stage_failure='+type(e).__name__)
    sys.exit(1)
"""
    require(exec_in(pid,["python","-c",loader,stage,url,str(payload_size),payload_sha],deadline,phase="stage_scoped_payload")=="staged","payload_stage_failed")
    emit(global_private_payload_verified=True)
def stage_worker(pid,stage,worker,deadline):
    digest=hashlib.sha256(worker.encode()).hexdigest()
    chunks=[worker[i:i+1800] for i in range(0,len(worker),1800)]
    writer="import pathlib,sys,hashlib; p=pathlib.Path(sys.argv[1]); f=p.open('xb'); f.write(''.join(sys.argv[2:]).encode()); f.close(); print(hashlib.sha256(p.read_bytes()).hexdigest())"
    actual=exec_in(pid,["python","-c",writer,stage+"/worker.sh",*chunks],deadline,phase="stage_worker_script")
    require(actual==digest,"worker_stage_digest_mismatch")
    emit(global_worker_script_verified=True)
    return digest
def materialize_worker(pid,stage,worker_sha,deadline):
    # Copy only the two exact staged files. GPU must independently verify them.
    code="""import hashlib,pathlib,sys
s=pathlib.Path(sys.argv[1])
for name,target,digest in [('payload.tar.gz','/tmp/native-payload.tar.gz',sys.argv[2]),('worker.sh','/tmp/native-worker.sh',sys.argv[3])]:
    b=(s/name).read_bytes()
    assert hashlib.sha256(b).hexdigest()==digest
    with open(target,'xb') as f:f.write(b)
    assert hashlib.sha256(pathlib.Path(target).read_bytes()).hexdigest()==digest
print('verified')"""
    require(exec_in(pid,["python","-c",code,stage,payload_sha,worker_sha],deadline,phase="materialize_staged_worker")=="verified","staged_worker_verification_failed")
    emit(gpu_staged_payload_and_script_verified=True)
def check_mount(pid,deadline):
    cmd=["python","-c","import pathlib,sys; assert any(l.split()[4]==sys.argv[1] for l in pathlib.Path('/proc/self/mountinfo').read_text().splitlines()); print('mounted')",mount]
    require(exec_in(pid,cmd,deadline,phase="mount_check")=="mounted","mount_not_present")
    emit(mount_verified=True)
def start_process(pid,args,deadline):
    cmd=["python","-c","import subprocess,sys,os; f=open('/tmp/native-worker.log','xb'); e=dict(os.environ); e.pop('HF_TOKEN',None); e.pop('HUGGINGFACE_HUB_TOKEN',None); subprocess.Popen(sys.argv[1:],stdin=subprocess.DEVNULL,stdout=f,stderr=f,env=e,start_new_session=True); print('started')",*args]
    require(exec_in(pid,cmd,deadline,phase="launch_process")=="started","worker_start_failed")
def ready(body,volume_id,kind,max_rate,deadline):
    require(time.monotonic()<deadline-90,"insufficient_time_for_start")
    pod=call("POST","pods",body)
    pid=quote(pod["id"],safe="")
    emit(phase=kind.lower()+"_allocated")
    # Price is rechecked immediately and on every readiness poll.
    until=min(deadline,time.monotonic()+180)
    while time.monotonic()<until:
        pod=call("GET","pods/"+pid)
        require(usd(pod["cost"])<=max_rate,"actual_price_above_cap")
        if pod.get("status")=="RUNNING":break
        time.sleep(4)
    else:raise RuntimeError("startup_timeout")
    require(any(x.get("volumeId")==volume_id and x.get("path")==mount for x in pod.get("mounts",{}).get("global",[])),"wrong_mount")
    if kind=="GPU":require(pod.get("gpu",{}).get("id")==body["gpu"]["id"],"wrong_GPU")
    else:require(not pod.get("gpu") and bool(pod.get("cpu")),"wrong_CPU")
    emit(phase=kind.lower()+"_ready",hourly_cost=float(usd(pod["cost"])))
    check_mount(pid,deadline)
    return pid

def controller():
    attempted=False;success=False
    try:
        # Never replay a completed workflow using rerun.
        require(os.environ["GITHUB_RUN_ATTEMPT"]=="1","rerun_forbidden")
        from verified_artifact_admission import self_test
        self_test()
        raw,storage=read_private_payload()
        emit(private_payload_verified=True,bytes=len(raw))
        del raw
        vols=all_items("global-volumes","globalVolumes")
        require(len(vols)==1,"global_volume_not_unique")
        volume_id=vols[0]["id"]
        require(not owned(),"duplicate_run")
        me=account()
        require(me["isAutoPayEnabled"] is False and usd(me["clientBalance"])>=CAP,"prepaid_budget_unavailable")
        require(not any(str(x.get("name","")).startswith(("native-diagnostic-","duplex-parity-")) for x in all_items("pods","pods")),"another_diagnostic_present")
        for _ in range(24):
            try:
                marker=guard_state(storage)
                age=time.time()-marker["started"]
                if 0<=age<=90:break
            except Exception:pass
            time.sleep(3)
        else:raise RuntimeError("watchdog_not_ready")
        # Absolute shared deadline begins from verified watchdog readiness.
        remaining=CONTROLLER_SECONDS-age
        deadline=min(t0+CONTROLLER_SECONDS,time.monotonic()+remaining)
        emit(watchdog_ready_readback=True)
        c=call("GET","catalog/cpus?include=AVAILABILITY&product=POD&vcpuCount=8")
        options=[]
        for x in c["cpus"]:
            if x.get("availability") not in ("LOW","MEDIUM","HIGH") or not x["vcpu"]["min"]<=8<=x["vcpu"]["max"] or not x.get("dataCenters") or not x["id"].lower().startswith(("cpu3c","cpu3g","cpu5c")):continue
            try:p=usd(x["price"]["securePerVcpu"])*8
            except (KeyError,TypeError,ValueError,RuntimeError,decimal.InvalidOperation):continue
            if 0<p<=MAX_CPU_RATE:options.append((p,-x["ramGbPerVcpu"],x["id"]))
        require(bool(options),"no_bounded_cpu")
        cpu_rate,_,cpu=min(options)
        emit(cpu_quote=float(cpu_rate),owner_cap=float(CAP),watchdog_seconds=WATCHDOG_SECONDS)
        common={"cloud":"SECURE","mounts":{"global":[{"volumeId":volume_id,"path":mount}]},"entrypoint":[],"cmd":["bash","-lc","sleep 3000"]}
        worker=r'''set -Eeuo pipefail
umask 077
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
unset HF_TOKEN HUGGINGFACE_HUB_TOKEN
scratch=$(mktemp -d /tmp/native-probe.XXXXXX)
out="$scratch/evidence"
mkdir "$out"
dest="$1"
publication="$2"
manifest="$3"
payload_sha="$4"
source_revision="$5"
deadline_utc="$6"
mkdir "$dest"
finish() {
  rc=$?
  trap - EXIT
  set +e
  printf '%s\n' "$rc" > "$out/exit-code.txt"
  date -u +%FT%TZ > "$out/finished.txt"
  if [[ -f /tmp/native-worker.log ]]; then cp /tmp/native-worker.log "$out/worker.log"; fi
  tar -C "$scratch" -czf "$scratch/evidence.tar.gz" evidence || exit 1
  test ! -e "$dest/evidence.tar.gz" || exit 1
  cp "$scratch/evidence.tar.gz" "$dest/evidence.tar.gz" || exit 1
  digest=$(sha256sum "$scratch/evidence.tar.gz" | cut -d' ' -f1)
  printf '%s  %s\n' "$digest" "$dest/evidence.tar.gz" | sha256sum -c - || exit 1
  printf '%s  evidence.tar.gz\n' "$digest" > "$dest/SHA256SUMS"
  python -c 'import json,sys,pathlib; p=pathlib.Path("/tmp/native-finished.json"); p.write_text(json.dumps(dict(exit_code=int(sys.argv[1]),archive_sha256=sys.argv[2])))' "$rc" "$digest"
  exit "$rc"
}
trap finish EXIT
date -u +%FT%TZ > "$out/started.txt"
printf '%s  /tmp/native-payload.tar.gz\n' "$payload_sha" | sha256sum -c -
cd "$scratch"
tar -xzf /tmp/native-payload.tar.gz
printf '%s  %s\n' '8fe25b7c7456ea1220f3a0b341ce9ea3b8888edb754eb50617e3f67e7848399a' Development/duplex/parity_only.py | sha256sum -c -
python -c 'import torch; assert torch.__version__=="2.10.0+cu128" and torch.version.cuda=="12.8" and torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported() and torch.cuda.get_device_properties(0).total_memory>=90000000000 and torch.cuda.get_device_name(0)=="NVIDIA RTX PRO 6000 Blackwell Server Edition"'
# Dependencies outside the pinned image are restricted to native inference.
timeout 100s bash -c 'apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq git ca-certificates libportaudio2 libsndfile1' > "$out/os-setup.log" 2>&1
python -m pip install --no-cache-dir --disable-pip-version-check --quiet virtualenv==20.32.0
python -m virtualenv --system-site-packages env
PY="$scratch/env/bin/python"
"$PY" -m pip install --no-cache-dir --disable-pip-version-check --quiet numpy==2.1.3 safetensors==0.4.5 sentencepiece==0.2.0 soundfile==0.14.0 requests==2.34.2 huggingface-hub==0.24.7 einops==0.7.0 sounddevice==0.5.0 sphn==0.1.12 aiohttp==3.10.11 pyloudnorm==0.2.0 scipy==1.18.1
"$PY" -m pip freeze > "$out/environment.lock"
"$PY" -c 'import torch, numpy, soundfile, pyloudnorm, sphn; assert torch.__version__=="2.10.0+cu128"'
git init source
git -C source remote add origin https://github.com/NVIDIA/personaplex.git
timeout 3m git -C source fetch --depth 1 origin "$source_revision"
git -C source checkout --detach FETCH_HEAD
test "$(git -C source rev-parse HEAD)" = "$source_revision"
test -z "$(git -C source status --porcelain)"
"$PY" -m compileall -q Development/duplex
"$PY" -c 'from Development.duplex.parity_only import check_module_identity; from pathlib import Path; check_module_identity(Path("Development/duplex"))'
"$PY" -m Development.duplex.global_cache --publication "$publication" --manifest-sha256 "$manifest" --local-cache "$scratch/cache" --receipt "$out/cache.json"
ln -s "$out/diagnostic/receipt.json" /tmp/native-result.json
"$PY" -u -m Development.duplex.parity_only --source "$scratch/source" --base "$scratch/cache/sha256/db1290db583cdaa6cb4de444ed279e0b586ca2a372b41434b07a7461c8c0e2f4/model.safetensors" --mimi "$scratch/cache/sha256/09b782f0629851a271227fb9d36db65c041790365f11bbe5d3d59369cf863f50/tokenizer-e351c8d8-checkpoint125.safetensors" --tokenizer "$scratch/cache/sha256/78d4336533ddc26f9acf7250d7fb83492152196c6ea4212c841df76933f18d2d/tokenizer_spm_32k_3.model" --output "$out/diagnostic" --precision bf16 --backend default --deadline-utc "$deadline_utc" --expected-torch '2.10.0+cu128' --expected-cuda '12.8' --expected-device 'NVIDIA RTX PRO 6000 Blackwell Server Edition'
'''
        stage=mount+"/validation/"+prefix+"-stage"
        cpu_deadline=min(deadline,time.monotonic()+CPU_SECONDS-60)
        guard_state(storage)
        attempted=True
        pid=ready(dict(common,name=prefix+"-cpu",cpu={"id":cpu,"vcpuCount":8},image="python:3.11-slim",disk=60),volume_id,"CPU",MAX_CPU_RATE,cpu_deadline)
        # Reuse the exact CPU installation method demonstrated in the successful
        # cache admission probe (47539137728), not the private binary transfer.
        source=Path("ops/verified_artifact_cache_worker.py").read_text()
        chunks=[source[i:i+2000] for i in range(0,len(source),2000)]
        writer="import pathlib,sys,hashlib; p=pathlib.Path('/tmp/cache-worker.py'); p.write_text(''.join(sys.argv[1:])); print(hashlib.sha256(p.read_bytes()).hexdigest())"
        actual=exec_in(pid,["python","-c",writer,*chunks],cpu_deadline,phase="install_cache_worker")
        require(actual==hashlib.sha256(source.encode()).hexdigest(),"worker_identity_mismatch")
        emit(cache_worker_installed=True)
        stage_private_payload(pid,storage,stage,cpu_deadline)
        worker_sha=stage_worker(pid,stage,worker,cpu_deadline)
        start_process(pid,["timeout","--kill-after=10s",str(max(10,int(cpu_deadline-time.monotonic()-10)))+"s","python","-u","/tmp/cache-worker.py","--verify",publication,manifest],cpu_deadline)
        prior=None
        while time.monotonic()<cpu_deadline:
            p=json.loads(exec_in(pid,["python","-c","from pathlib import Path; p=Path('/tmp/verified-artifact-cache-status.json'); print(p.read_text() if p.exists() else '{}')"],cpu_deadline))
            safe={k:p[k] for k in ("state","phase","artifact","bytes_done","bytes_total","failure_type") if k in p}
            if safe!=prior:emit(cache_progress=safe);prior=safe
            require(p.get("state")!="failed","cache_verify_failed")
            if p.get("state")=="verified":
                require(p.get("phase")=="fresh_verify" and p.get("manifest_sha256")==manifest and p.get("artifact_count")==3,"cache_identity_mismatch")
                break
            time.sleep(10)
        else:raise RuntimeError("cpu_cache_deadline")
        verified_at=time.monotonic()
        require(cleanup(prefix+"-cpu"),"cpu_cleanup_unverified")
        emit(fresh_cache_verified=True,cpu_absent=True)
        require(time.monotonic()-verified_at<=300,"stale_cache_receipt")
        require(any(j["name"]=="validate (watchdog)" and j["status"]=="in_progress" for j in jobs()),"watchdog_not_ready")
        require(not owned(),"prior_cpu_not_absent")
        me=account()
        require(me["isAutoPayEnabled"] is False and usd(me["clientBalance"])>=RESERVE+MAX_GPU_RATE*D(WATCHDOG_SECONDS)/D(3600),"gpu_budget_unavailable")
        g=call("GET","catalog/gpus?include=AVAILABILITY&product=POD&cloud=SECURE&count=1")
        preference=["NVIDIA RTX PRO 6000 Blackwell Server Edition"]
        opts=[]
        for x in g["gpus"]:
            if x.get("id") not in preference or x.get("secure") is not True or x.get("memory",0)<90 or x.get("availability") not in ("LOW","MEDIUM","HIGH"):continue
            p=usd(x["price"]["secure"])
            if 0<p<=D("2.69"):opts.append((preference.index(x["id"]),p,x["id"]))
        require(bool(opts),"no_bounded_gpu")
        _,gpu_rate,gpu=min(opts)
        require(deadline-time.monotonic()>=22*60,"insufficient_gpu_time")
        emit(gpu_quote=float(gpu_rate),gpu_type=gpu,allocation_authorized_scope="synthetic_only")
        guard_state(storage)
        pid=ready(dict(common,name=prefix+"-gpu",gpu={"id":gpu,"count":1,"minCudaVersion":"12.8","minRamPerGpu":32,"minVcpuCountPerGpu":4},image="pytorch/pytorch:2.10.0-cuda12.8-cudnn9-runtime@sha256:b85566342b86d13a67712e9315d40cdc2dad7f8d86df1aff3831f80835edbcca",disk=60),volume_id,"GPU",MAX_GPU_RATE,deadline)

        materialize_worker(pid,stage,worker_sha,deadline)
        # Unique immutable destination, only evidence retained; no private data in Git.
        dest=mount+"/validation/"+prefix
        seconds=int(deadline-time.monotonic()-90)
        require(seconds>=15*60,"insufficient_worker_time")
        deadline_utc=datetime.datetime.fromtimestamp(time.time()+seconds-25,datetime.timezone.utc).isoformat()
        start_process(pid,["timeout","--signal=TERM","--kill-after=20s",str(seconds)+"s","bash","/tmp/native-worker.sh",dest,publication,manifest,payload_sha,source_revision,deadline_utc],deadline)
        emit(native_worker_started=True)
        prev=None
        while time.monotonic()<deadline-30:
            guard_state(storage)
            # Expose only status booleans. Numerical logits and errors stay private.
            code="""import hashlib,json,pathlib,sys
p=pathlib.Path('/tmp/native-result.json')
f=pathlib.Path('/tmp/native-finished.json')
raw=p.read_bytes() if p.is_file() else b''
r=json.loads(raw) if raw else {}
if raw:
    q=pathlib.Path(sys.argv[1])/'partial'/('receipt-'+hashlib.sha256(raw).hexdigest()+'.json')
    q.parent.mkdir(exist_ok=True)
    if not q.exists():
        with q.open('xb') as h:h.write(raw)
    assert q.read_bytes()==raw
coverage=r.get('stream_parity',[])
future=r.get('future_user',{})
training=r.get('training_mode_future_user',{})
complete=(r.get('synthetic_only') is True and r.get('strict_loaded') is True and r.get('optimizer_updates')==0 and r.get('thresholds')=={'max_abs':.5,'rms':.08,'top1_agreement':.90,'future_max_abs':1e-4} and len(coverage)==9 and all(x['stream']==k and x['expected']==197 and x['compared']==197 and not x['missing'] and not x['extra'] and x['duplicates']==0 for k,x in enumerate(coverage)) and len(future.get('variants',[]))==6 and len(training.get('variants',[]))==6)
gate=(complete and all(x['passed'] for x in coverage) and future['passed'] and training['passed'])
complete=bool(complete and r.get('synthetic_parity_pass') is gate and r.get('status')==('pass' if gate else 'numerical_failure'))
v={'worker_status':r.get('status','setup'),'checkpoint_loaded':r.get('strict_loaded') is True,'parity_pass':r.get('synthetic_parity_pass'),'causal_eval_pass':future.get('passed'),'causal_training_pass':training.get('passed'),'optimizer_updates':r.get('optimizer_updates',0),'receipt_complete':complete,'receipt_sha256':hashlib.sha256(raw).hexdigest() if raw else None}
if f.is_file():v['finished']=json.loads(f.read_text())
print(json.dumps(v))"""
            p=json.loads(exec_in(pid,["python","-c",code,dest],deadline))
            if p!=prev:emit(**p);prev=p
            if "finished" in p:
                f=p["finished"]
                require(re.fullmatch(r"[a-f0-9]{64}",f["archive_sha256"]) is not None,"invalid_evidence_digest")
                # Reopen the private archive independently of worker publication.
                digest=exec_in(pid,["python","-c","import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())",dest+"/evidence.tar.gz"],deadline)
                require(digest==f["archive_sha256"],"archive_readback_mismatch")
                emit(private_archive_verified=True,archive_sha256=digest)
                if p["receipt_complete"]:
                    verify_code="""import hashlib,sys,tarfile,json
with tarfile.open(sys.argv[1],'r:gz') as t:
    raw=t.extractfile('evidence/diagnostic/receipt.json').read()
    fixture=t.extractfile('evidence/diagnostic/fixture.json').read()
    r=json.loads(raw)
    assert hashlib.sha256(raw).hexdigest()==sys.argv[2]
    assert hashlib.sha256(fixture).hexdigest()==r['fixture_sha256']
print('verified')"""
                    require(exec_in(pid,["python","-c",verify_code,dest+"/evidence.tar.gz",p["receipt_sha256"]],deadline)=="verified","archive_member_readback_failed")
                success=(p["receipt_complete"] and p["optimizer_updates"]==0 and ((f["exit_code"]==0 and p["parity_pass"] is True) or (f["exit_code"]==2 and p["parity_pass"] is False)))
                emit(diagnostic_completed=success,synthetic_parity_pass=p["parity_pass"],optimizer_updates=p["optimizer_updates"])
                break
            time.sleep(15)
        else:raise RuntimeError("native_worker_deadline")
    except Exception as e:
        emit(controller_failure_type=type(e).__name__)
        if isinstance(e,RuntimeError) and re.fullmatch("[a-zA-Z0-9_]+",str(e)):emit(controlled_failure=str(e))
    finally:
        ok=cleanup() if attempted else not owned()
        emit(all_run_pods_absent=ok,controller_elapsed_seconds=round(time.monotonic()-t0,3),diagnostic_evidence_complete=success)
    return 0 if success and ok else 1

if __name__=="__main__":
    sys.exit(watchdog() if os.environ["ROLE"]=="watchdog" else controller())
