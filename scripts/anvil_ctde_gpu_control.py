"""Single disposable two-GPU runtime qualification with an off-Pod watchdog.

No scientific assessment, no protected material, no production promotion,
no persistent model publication, no second create on ambiguous acknowledgement.
"""
from datetime import datetime,timedelta,timezone
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from io import BytesIO
from secrets import token_hex
import gzip,json,os,re,subprocess,sys,tarfile,time
from urllib.error import URLError
import anvil_global_audit_control as audit
from anvil_live_pod_gateway import make_prebuilt_payload
from hephaestus.infrastructure.secrets import EnvironmentSecretsProvider
from hephaestus.providers.runpod.anvil_ctde_lease import (
    CTDEPodIdentity,BASE_NAME,GPU_COUNT,DISK_GB,DISK_ALLOWANCE,LEASE_SECONDS,MAX_COST,GPU_SKU)
from hephaestus.providers.runpod.anvil_live_lease import GLOBAL,REGIONAL,IMAGE,CLEANUP_RESERVE_SECONDS,fundable
from hephaestus.providers.runpod.anvil_live_retention import AnvilRetainedWriter
from hephaestus.providers.runpod.anvil_live_startup import gateway_launch,health_probe
from hephaestus.providers.runpod.anvil_live_transport import DirectAnvilGatewayClient,new_session_tls
from hephaestus.providers.runpod.config import RunPodConfig
from hephaestus.providers.runpod.cost_intelligence import ReadOnlyRunPodPricing,usd
from hephaestus.providers.runpod.execution import RunPodExecutionAdapter,RunPodApiError
from hephaestus.providers.runpod.global_volume import GlobalVolumeConfig
from hephaestus.providers.runpod.storage import RunPodNetworkVolumeStorage
from hephaestus.storage.filesystem import FileSystemArtifactStore
from hephaestus.storage.verified import canonical_bytes,read_verified_json
from hephaestus.schemas.anvil_ctde import digest
from hephaestus.training.anvil_role_replay import SOURCE_COMMIT,BUILDER_PATH,RUNNER_PATH,BUILDER_BLOB,RUNNER_BLOB,_source

ROOT=Path(__file__).resolve().parents[1]
LAUNCH=ROOT/"configs/research/anvil_ctde_gpu_qualification.json"
SOURCE_PATHS=("src","scripts","configs/models","configs/research/anvil_runtime_image_qualification.json",
              "configs/research/anvil_ctde_acceptance.json","requirements-anvil-live.lock",
              "requirements-anvil-constrained-cpu.lock","docs/evidence/role-model-stack-v1/certification.json")
WATCHDOG="anvil-ctde-gpu-watchdog.yml"
PRIOR_PODS=("olthatsslcrsh4","u77x59gzj3tcjh","6rlg2wzs10vgcu")

def now():return datetime.now(timezone.utc)
def load_launch():
    if any(os.environ.get(k)!=v for k,v in {
        "GITHUB_REPOSITORY":"kys928/Hephaestus","GITHUB_REF":"refs/heads/feature/anvil-integration",
        "GITHUB_ACTOR":"kys928","GITHUB_EVENT_NAME":"push","GITHUB_RUN_ATTEMPT":"1"}.items()):
        raise PermissionError("fresh operator activation required")
    x=json.loads(LAUNCH.read_bytes())
    if (x.get("schema")!="anvil.ctde-gpu-qualification-launch.v1"
        or x.get("scope")!="disposable_diagnosis_full_and_planner_frozen"
        or x.get("campaign")!="20261206-post-cache-distributed-02"
        or x.get("maximum_pods")!=1 or x.get("gpu_count")!=GPU_COUNT
        or x.get("sku")!=GPU_SKU or x.get("lease_seconds")!=LEASE_SECONDS
        or Decimal(x["maximum_usd"])!=MAX_COST or x.get("disk_gb")!=DISK_GB
        or x.get("protected_evaluation") is not False or x.get("production_promotion") is not False
        or not re.fullmatch(r"[a-f0-9]{64}",x["overlay_sha256"])
        or not re.fullmatch(r"[a-f0-9]{40}",x["qualified_source"])
        or type(x["cpu_run_id"]) is not int):
        raise PermissionError("qualification authorization changed")
    return x

def provider_for(region,root):
    return RunPodExecutionAdapter(RunPodConfig(region,REGIONAL,
       "https://s3api-eu-cz-1.runpod.io","https://api.runpod.io/v2"),EnvironmentSecretsProvider(),state_root=root)

def mailbox(marker):
    config=RunPodConfig("EU-CZ-1",REGIONAL,"https://s3api-eu-cz-1.runpod.io","https://api.runpod.io/v2")
    storage=RunPodNetworkVolumeStorage.from_boto3(config,EnvironmentSecretsProvider())
    storage.head_volume()
    return AnvilRetainedWriter(storage.client,REGIONAL,marker)

def require_source(x):
    run=audit.read_json(audit.GITHUB+"/actions/runs/"+str(x["cpu_run_id"]),os.environ["GITHUB_TOKEN"])
    if (run.get("conclusion")!="success" or run.get("head_sha")!=x["qualified_source"]
        or run.get("path")!=".github/workflows/anvil-ctde-overlay-cpu.yml"
        or run.get("head_branch")!="feature/anvil-integration" or run.get("event")!="push"):
        raise PermissionError("pinned-image qualification is not successful for the approved source")
    subprocess.run(["git","diff","--quiet",x["qualified_source"],"HEAD","--",*SOURCE_PATHS],cwd=ROOT,check=True)
    if subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()!=os.environ["GITHUB_SHA"]:
        raise PermissionError("checkout differs from activation")

def source_archive():
    raw=subprocess.check_output(["git","archive","--format=tar","HEAD",*SOURCE_PATHS],cwd=ROOT)
    out=BytesIO()
    with tarfile.open(fileobj=BytesIO(raw),mode="r:") as source,tarfile.open(fileobj=out,mode="w") as archive:
        for member in source:
            if not (member.isdir() or member.isfile()):raise ValueError("unexpected source member")
            archive.addfile(member,source.extractfile(member) if member.isfile() else None)
        for path,blob in ((BUILDER_PATH,BUILDER_BLOB),(RUNNER_PATH,RUNNER_BLOB)):
            data=_source(ROOT,path,blob)
            info=tarfile.TarInfo("ctde-frozen-source/"+path);info.size=len(data);info.mode=0o600
            archive.addfile(info,BytesIO(data))
    if out.tell()>64*1024**2:raise ValueError("source archive exceeds bound")
    return gzip.compress(out.getvalue(),mtime=0)

def no_previous_pod(provider):
    for pod_id in PRIOR_PODS:
        try:provider.get_pod(pod_id)
        except RunPodApiError as e:
            if e.status_code!=404:raise
        else:raise PermissionError("previous Anvil Pod remains active")
    if any(str(row.get("name","")).startswith(BASE_NAME+"-") for row in provider.list_pods()):
        raise PermissionError("another CTDE qualification Pod remains active")

def placement():
    pricing=ReadOnlyRunPodPricing(bearer_token=os.environ["RUNPOD_API_KEY"])
    base="https://api.runpod.io/v2"
    if pricing._request(base+"/global-volumes/"+GLOBAL,"GET",None).get("id")!=GLOBAL:
        raise PermissionError("Global Volume identity differs")
    rows=pricing._request(base+"/catalog/datacenters","GET",None)
    rows=rows.get("dataCenters",rows.get("datacenters",[])) if isinstance(rows,dict) else rows
    from hephaestus.providers.runpod.anvil_hardware import valid_region
    from concurrent.futures import ThreadPoolExecutor
    def observe(region):
        try:
            d=pricing._request(base+"/catalog/datacenters/"+region+"?include=GPU_AVAILABILITY","GET",None)
            if d.get("id")!=region:return None
            hits=[q for q in d.get("gpuAvailability",[]) if q.get("id")==GPU_SKU and q.get("availability") in ("HIGH","MEDIUM","LOW")]
            return ({"region":region,"stock":hits[0]["availability"]} if len(hits)==1 else None)
        except Exception:return None
    with ThreadPoolExecutor(max_workers=4) as pool:
        candidates=[q for q in pool.map(observe,sorted({r["id"] for r in rows if valid_region(r.get("id"))})) if q]
    if not candidates:raise RuntimeError("no catalog candidate; no allocation")
    candidates.sort(key=lambda q:({"HIGH":0,"MEDIUM":1,"LOW":2}[q["stock"]],q["region"]))
    account=pricing.account()
    eligible=[]
    for chosen in candidates:
        try:
            quote=pricing.quote_gpu(gpu_id=GPU_SKU,datacenter_id=chosen["region"],cloud="SECURE")
            hourly=GPU_COUNT*quote.price_usd_per_hour+DISK_ALLOWANCE
            if quote.gpu_memory_gb>=48 and fundable(account,hourly,LEASE_SECONDS,budget=MAX_COST):
                eligible.append(dict(chosen,sku=GPU_SKU,maximum_rate=str(hourly),vram_per_gpu_gb=quote.gpu_memory_gb))
        except Exception as exc:
            print("CTDE_QUOTE_REJECTED="+json.dumps({"region":chosen["region"],"type":type(exc).__name__}),flush=True)
    print("CTDE_ELIGIBLE_PLACEMENTS="+json.dumps(eligible,sort_keys=True),flush=True)
    if not eligible:raise PermissionError("fresh funding or exact quote failed")
    return eligible[0]

def validate_intent(intent,identity,plan):
    if (not intent or intent.get("activation")!=identity.marker or intent.get("operation_id")!=identity.operation_id
        or intent.get("plan_ref")!=plan or intent.get("gpu_count")!=GPU_COUNT or intent.get("sku")!=GPU_SKU
        or intent.get("maximum_usd")!=str(MAX_COST) or intent.get("lease_seconds")!=LEASE_SECONDS
        or intent.get("disk_gb")!=DISK_GB or not 0<Decimal(intent["maximum_rate"])<=MAX_COST):
        raise PermissionError("watchdog intent scope differs")
    return {"region":intent["region"],"sku":intent["sku"],"maximum_rate":Decimal(intent["maximum_rate"])}

def retain(box,artifacts,doc):
    raw=canonical_bytes(doc);ref=artifacts.put_bytes(raw,media_type="application/json").artifact_ref
    box.retain(ref,artifacts)
    return ref

def controller(x,identity,box,root):
    plan=digest(x);provider=provider_for("EU-CZ-1",root/"provider")
    artifacts=FileSystemArtifactStore(root/"objects")
    known=set();receipt_ref=None;failure=None;start=now();selected=None;stage="source_verification"
    try:
        require_source(x)
        overlay=Path(os.environ["CTDE_OVERLAY"]).read_bytes()
        if sha256(overlay).hexdigest()!=x["overlay_sha256"]:raise PermissionError("overlay artifact differs")
        source=source_archive();payload=make_prebuilt_payload(source,overlay)
        lock_hash=sha256((ROOT/"requirements-anvil-live.lock").read_bytes()).hexdigest()
        audit.WATCHDOG_FILE=WATCHDOG
        hard=audit.active_watchdog(identity.marker,lease_seconds=LEASE_SECONDS)
        deadline=hard-timedelta(seconds=CLEANUP_RESERVE_SECONDS+60)
        if now()+timedelta(minutes=30)>=deadline:raise PermissionError("insufficient qualification lease")
        no_previous_pod(provider)
        if box.allocation_intent(plan) is not None or identity.discover(provider):
            raise PermissionError("one-use allocation already consumed")
        stage="placement"
        selected=placement()
        provider=provider_for(selected["region"],root/"provider")
        if now()+timedelta(minutes=30)>=deadline:raise PermissionError("insufficient lease after quote")
        print("CTDE_SELECTED_PLACEMENT="+json.dumps(selected,sort_keys=True),flush=True)
        token=token_hex(32);print("::add-mask::"+token,flush=True)
        certificate,tls=new_session_tls(deadline);print("::add-mask::"+tls["ANVIL_TLS_KEY_B64"],flush=True)
        entry,cmd=gateway_launch((ROOT/"scripts/anvil_live_pod_gateway.py").read_bytes())
        intent={"schema":"anvil.first-live-allocation-intent.v1","plan_ref":plan,"activation":identity.marker,
                "operation_id":identity.operation_id,"gpu_count":GPU_COUNT,"sku":GPU_SKU,"region":selected["region"],
                "maximum_rate":selected["maximum_rate"],"maximum_usd":str(MAX_COST),
                "lease_seconds":LEASE_SECONDS,"disk_gb":DISK_GB,"deadline":deadline.isoformat(),
                "source_sha256":sha256(source).hexdigest(),"setup_payload_sha256":sha256(payload).hexdigest()}
        box.consume_allocation(plan,intent)
        body={"name":BASE_NAME,"gpu":{"id":GPU_SKU,"count":GPU_COUNT},"cloud":"SECURE","dataCenterIds":[selected["region"]],
              "image":IMAGE,"disk":DISK_GB,"mounts":GlobalVolumeConfig(GLOBAL).mounts(),"ports":["8787/tcp"],
              "entrypoint":entry,"cmd":cmd,"env":{**tls,"ANVIL_LIVE_ACTIVATION":identity.marker,
                  "ANVIL_CTDE_QUALIFICATION":"distributed-runtime-v1","ANVIL_LIVE_TOKEN":token,
                  "ANVIL_GPU_SKU":GPU_SKU,"ANVIL_DEADLINE_UTC":deadline.isoformat(),
                  "ANVIL_SOURCE_SHA256":intent["source_sha256"],"ANVIL_PACKAGE_LOCK_SHA256":lock_hash,
                  "ANVIL_SETUP_PAYLOAD_SHA256":intent["setup_payload_sha256"]}}
        # Never retry this call, even on an HTTP/provider acknowledgement failure.
        stage="provider_create"
        pod=provider._create_pod(body,operation_id=identity.marker,gpu_type_ids=[GPU_SKU])
        pod_id=pod["id"]
        if not re.fullmatch(r"[A-Za-z0-9]{4,40}",pod_id):raise PermissionError("invalid created Pod ID")
        known.add(pod_id);print("CTDE_EXACT_POD="+pod_id,flush=True)
        def check():
            observed=provider.get_pod(pod_id)
            if not identity.qualified(observed,**validate_intent(intent,identity,plan)):raise PermissionError("provider resource differs")
            return observed
        stage="provider_admission"
        check()
        box.publish_message("runtime",{"pod_id":pod_id,"activation":identity.marker,"plan_ref":plan})
        client=DirectAnvilGatewayClient(pod_id,token,deadline,certificate,check)
        health_deadline=min(deadline,now()+timedelta(minutes=8))
        previous=None
        while now()<health_deadline:
            h=health_probe(client)
            if h!=previous:print("CTDE_HEALTH="+json.dumps(h),flush=True);previous=h
            if h["reason"]=="ready":break
            time.sleep(3)
        else:raise TimeoutError("GPU gateway health unavailable")
        stage="worker_setup"
        setup=client.execute("setup",payload)
        if setup!={"source_sha256":intent["source_sha256"],"lock_sha256":lock_hash,"setup_payload_sha256":intent["setup_payload_sha256"]}:
            raise PermissionError("worker setup differs")
        print("CTDE_WORKER_SETUP_VERIFIED=true",flush=True)
        stage="real_model_qualification"
        result=client.execute("qualify",b"{}")
        if result.get("pod_id")!=pod_id:raise PermissionError("worker result Pod identity differs")
        receipt_ref=retain(box,artifacts,result)
        print("CTDE_REAL_GPU_RECEIPT_REF="+receipt_ref,flush=True)
        print("CTDE_REAL_GPU_RESULT="+json.dumps(result,sort_keys=True),flush=True)
        if (result.get("schema")!="anvil.ctde-real-gpu-qualification.v1" or result.get("world_size")!=2
            or result.get("backend")!="nccl" or [r["role"] for r in result["roles"]]!=["diagnosis","planner"]
            or result["roles"][0].get("full_weight_update") is not True
            or result["roles"][0].get("checkpoint_restore_verified") is not True
            or result.get("acquired_cache",{}).get("all_sha256_verified") is not True
            or result.get("acquired_cache",{}).get("files")!=34):
            raise RuntimeError("real qualification incomplete")
    except Exception as e:
        chain=[];cause=e
        while cause is not None and len(chain)<8:
            status=getattr(cause,"status_code",getattr(cause,"code",None))
            chain.append({"type":type(cause).__name__,
                          "http_status":status if type(status) is int and 100<=status<=599 else None})
            cause=cause.__cause__
        failure={"stage":stage,"type":type(e).__name__,"detail":getattr(e,"diagnostic",{}),"cause_chain":chain}
        print("CTDE_CONTROLLER_FAILURE="+json.dumps(failure,sort_keys=True),flush=True)
    finally:
        cleanup=identity.cleanup(provider,known_ids=known)
        terminal={"plan_ref":plan,"activation":identity.marker,"known_pod_ids":sorted(known),
                  "receipt_ref":receipt_ref,"primary_cleanup_confirmed":cleanup,"failure":failure,
                  "selected":selected,"elapsed_seconds":(now()-start).total_seconds(),"scientific_claim":False}
        box.publish_message("terminal-request",terminal)
        print("CTDE_GPU_MISSION_TERMINAL="+json.dumps(terminal,sort_keys=True),flush=True)
        output=Path(os.environ["CTDE_RESULT_DIR"]);output.mkdir(parents=True,exist_ok=True)
        (output/"terminal.json").write_bytes(canonical_bytes(terminal))
        if receipt_ref:(output/"receipt.json").write_bytes(canonical_bytes(read_verified_json(box,receipt_ref)))
    if failure or not cleanup:raise SystemExit(1)

def watchdog(x,identity,box,root,mode):
    plan=digest(x);provider=provider_for("EU-CZ-1",root/"provider")
    if mode=="prime":
        no_previous_pod(provider)
        if identity.discover(provider) or box.allocation_intent(plan) is not None:
            raise PermissionError("already allocated or consumed")
        print("CTDE_WATCHDOG_READY=true",flush=True)
        return
    jobs=audit.read_json(audit.GITHUB+"/actions/runs/"+os.environ["GITHUB_RUN_ID"]+"/jobs",os.environ["GITHUB_TOKEN"])["jobs"]
    jobs=[j for j in jobs if j["name"]=="watchdog" and j["status"]=="in_progress"]
    if len(jobs)!=1:raise PermissionError("watchdog job not uniquely active")
    started=datetime.fromisoformat(jobs[0]["started_at"].replace("Z","+00:00"))
    deadline=started+timedelta(seconds=LEASE_SECONDS)
    known=set();terminal=None;errors=0
    try:
        while (deadline-now()).total_seconds()>CLEANUP_RESERVE_SECONDS:
            try:
                rows=identity._known_live(provider,known)
                errors=0
            except (RunPodApiError,URLError,TimeoutError,OSError):
                errors+=1
                if errors>=3:raise RuntimeError("provider readback lost")
                time.sleep(5);continue
            if rows:
                intent=box.allocation_intent(plan)
                scope=validate_intent(intent,identity,plan)
                if len(rows)!=1 or not identity.qualified(rows[0],**scope):
                    raise PermissionError("unexpected exact qualification allocation")
            try:
                terminal=box.read_message("terminal-request")
            except FileNotFoundError:pass
            if terminal is not None:
                if terminal["activation"]!=identity.marker or terminal["plan_ref"]!=plan:
                    raise PermissionError("terminal scope differs")
                known.update(terminal["known_pod_ids"])
                if terminal["primary_cleanup_confirmed"] is True:break
            if known and not rows and terminal is None:
                # The controller may still be writing its final receipt; keep
                # supervision until terminal or the hard cleanup reserve.
                pass
            time.sleep(5)
    finally:
        cleanup=identity.cleanup(provider,known_ids=known)
        report={"schema":"anvil.ctde-runtime-review.v1","activation":identity.marker,"plan_ref":plan,
                "known_pod_ids":sorted(known),"independent_cleanup_confirmed":cleanup,
                "terminal_observed":terminal is not None,"scientific_claim":False}
        if terminal and terminal.get("receipt_ref"):
            doc=read_verified_json(box,terminal["receipt_ref"])
            if doc.get("pod_id") not in known:raise PermissionError("retained receipt Pod differs")
            report.update(receipt_ref=terminal["receipt_ref"],receipt_hash_verified=True)
        box.publish_message("terminal-review",report)
        print("CTDE_WATCHDOG_TERMINAL="+json.dumps(report,sort_keys=True),flush=True)

def main():
    x=load_launch();marker=os.environ["GITHUB_SHA"];identity=CTDEPodIdentity(marker)
    box=mailbox(marker)
    mode=sys.argv[1]
    with TemporaryDirectory(prefix="ctde-runtime-"+mode+"-") as root:
        if mode=="controller":controller(x,identity,box,Path(root))
        elif mode in ("prime","watch"):watchdog(x,identity,box,Path(root),mode)
        else:raise ValueError("unknown qualification operation")
if __name__=="__main__":main()
