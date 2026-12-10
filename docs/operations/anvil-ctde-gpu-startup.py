"""One fresh, bounded Blackwell startup-only qualification. No training or persistent export."""
import json, os, re, sys, time, runpy
from pathlib import Path
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from tempfile import TemporaryDirectory
from secrets import token_hex
from hashlib import sha256
from base64 import b64encode
from urllib.request import urlopen
import anvil_global_audit_control as audit
from anvil_ctde_sequential_control import provider_for, mailbox, no_previous_pod
from anvil_ctde_registry import verify_public_image
from hephaestus.schemas.anvil_ctde import digest
from hephaestus.storage.verified import canonical_bytes
from hephaestus.providers.runpod.anvil_ctde_sequential_lease import SequentialPodIdentity, GPU_SKU, DISK_GB, DISK_ALLOWANCE, MAX_RATE
from hephaestus.providers.runpod.anvil_live_lease import GLOBAL
from hephaestus.providers.runpod.global_volume import GlobalVolumeConfig
from hephaestus.providers.runpod.anvil_live_startup import health_probe
from hephaestus.providers.runpod.anvil_live_transport import DirectAnvilGatewayClient, new_session_tls, WorkerOperationFailure
from hephaestus.providers.runpod.execution import RunPodApiError, validate_create_mounts
from hephaestus.providers.runpod.cost_intelligence import ReadOnlyRunPodPricing

HERE=Path(__file__).resolve().parent
CPU=runpy.run_path(str(HERE/"anvil-ctde-runpod-pull.py"))
IMAGE=CPU["IMAGE"]; CHILD=CPU["CHILD"]; MANIFEST=CPU["MANIFEST"]; SOURCE=CPU["SOURCE"]; LOCK=CPU["LOCK"]
WORKER=(HERE/"anvil-ctde-gpu-startup-worker.py").read_bytes()
WORKFLOW="anvil-ctde-gpu-startup-02.yml"
BASE="hephaestus-anvil-ctde-gpu-startup"
REGION="EU-CZ-1"; LEASE=390; STARTUP=300; CLEANUP=60; MAX_COST=Decimal(".31")
CPU_MARKER="e64c21db96c62754e08dc00615b5ebac9b52598e"
CPU_ID="m2jlx6dcgwg9db"
PRIOR_GPU_MARKER="6ff77ab051217268fed13a45ef37972014b7e8f5"
PRIOR_GPU_ID="w5sb6y5exo6nox"
PRIOR_GPU_PLAN="sha256:c94c7b509a7f1da64bf60e98a605cf0308725143fcfee4ffeafaf4f55a11059e"
SCOPE={"schema":"anvil.gpu.startup-only.v1","campaign":"20261208-blackwell-startup-02",
    "image":IMAGE,"amd64":CHILD,"runtime_manifest":MANIFEST,"worker_sha256":sha256(WORKER).hexdigest(),
    "region":REGION,"sku":GPU_SKU,"gpu_count":1,"disk_gb":DISK_GB,"global_volume":GLOBAL,
    "maximum_rate_usd":str(MAX_RATE),"maximum_usd":str(MAX_COST),"lease_seconds":LEASE,
    "startup_seconds":STARTUP,"maximum_pods":1,"role":"diagnosis","training":False,"persistent_export":False}
PLAN=digest(SCOPE)
def now():return datetime.now(timezone.utc)
class Identity(SequentialPodIdentity):
    @property
    def name(self):return BASE+"-"+self.operation_id[:32]

def funded(account,rate):
    hours=Decimal(LEASE)/3600
    return (not account.autopay_enabled and 0<rate<=MAX_RATE and rate*hours<=MAX_COST
        and account.credit_balance_usd>=(rate+account.already_spending_usd_per_hour)*hours+Decimal(".05"))

def request_body(marker,token,tls,deadline):
    # Fixed executable bytes, not a remote shell or an operator-provided command.
    payload=b64encode(WORKER).decode()
    code=("import base64,runpy;from pathlib import Path;"
          "p=Path('/tmp/anvil-gpu-startup-worker.py');"
          f"p.write_bytes(base64.b64decode({payload!r}));runpy.run_path(str(p),run_name='__main__')")
    return {"name":BASE,"gpu":{"id":GPU_SKU,"count":1},"cloud":"SECURE","dataCenterIds":[REGION],
        "image":IMAGE,"disk":DISK_GB,"mounts":GlobalVolumeConfig(GLOBAL).mounts(),"ports":["8787/tcp"],
        "entrypoint":["python","-u","-c"],"cmd":[code],
        "env":{**tls,"ANVIL_LIVE_ACTIVATION":marker,"ANVIL_CTDE_QUALIFICATION":"sequential-runtime-v1",
            "ANVIL_LIVE_TOKEN":token,"ANVIL_PREBUILT_RUNTIME":"1","ANVIL_GPU_SKU":GPU_SKU,
            "ANVIL_DEADLINE_UTC":deadline.isoformat(),"ANVIL_SETUP_DEADLINE_UTC":deadline.isoformat(),
            "ANVIL_SOURCE_SHA256":SOURCE,"ANVIL_PACKAGE_LOCK_SHA256":LOCK,"ANVIL_SETUP_PAYLOAD_SHA256":MANIFEST}}

def verify_schema(body):
    from jsonschema import Draft202012Validator
    with urlopen("https://api.runpod.io/v2/openapi.json",timeout=10) as stream: spec=json.load(stream)
    route=next(p for p in ("/v2/pods","/pods") if p in spec["paths"])
    schema=spec["paths"][route]["post"]["requestBody"]["content"]["application/json"]["schema"]
    errors=list(Draft202012Validator({"components":spec["components"],"allOf":[schema]}).iter_errors(body))
    if errors: raise ValueError("provider request schema rejected: "+str([(list(e.absolute_path),e.validator) for e in errors]))

def predecessor(provider):
    no_previous_pod(provider)
    box=mailbox(CPU_MARKER)
    intent=box.allocation_intent(CPU["STARTUP_PLAN"])
    t=box.read_message("terminal-request"); w=box.read_message("terminal-review")
    result=t["result"]
    if not (intent and intent["activation"]==t["activation"]==w["activation"]==CPU_MARKER
        and t["plan_ref"]==w["plan_ref"]==CPU["STARTUP_PLAN"]
        and t["failure"] is None and t["cleanup"] is True and w["cleanup"] is True
        and t["known"]==w["known"]==[CPU_ID] and result["pod_id"]==CPU_ID
        and result["actual_image_start"] is True and result["setup_verified"] is True and result["image"]==IMAGE):
        raise PermissionError("CPU predecessor receipt differs")
    try:provider.get_pod(CPU_ID)
    except RunPodApiError as e:
        if e.status_code!=404:raise
    else:raise PermissionError("previous CPU Pod remains")
    prior=mailbox(PRIOR_GPU_MARKER)
    prior_intent=prior.allocation_intent(PRIOR_GPU_PLAN)
    previous=prior.read_message("terminal-request"); review=prior.read_message("terminal-review")
    if not (prior_intent and prior_intent["activation"]==previous["activation"]==review["activation"]==PRIOR_GPU_MARKER
        and previous["plan_ref"]==review["plan_ref"]==PRIOR_GPU_PLAN
        and previous["cleanup"] is True and review["cleanup"] is True
        and previous["known"]==review["known"]==[PRIOR_GPU_ID]
        and previous["baked_setup_verified"] is True):
        raise PermissionError("prior GPU startup intent not reconciled")
    try:provider.get_pod(PRIOR_GPU_ID)
    except RunPodApiError as e:
        if e.status_code!=404:raise
    else:raise PermissionError("previous GPU startup Pod remains")
    if any(str(row.get("name","")).startswith(("hephaestus-anvil-image-pull-",BASE+"-")) for row in provider.list_pods()):
        raise PermissionError("competing startup Pod remains")

def preflight(provider):
    predecessor(provider)
    registry=verify_public_image(IMAGE)
    if registry["amd64_manifest_digest"]!=CHILD:raise PermissionError("registry child differs")
    price=ReadOnlyRunPodPricing(bearer_token=os.environ["RUNPOD_API_KEY"])
    if price._request("https://api.runpod.io/v2/global-volumes/"+GLOBAL,"GET",None).get("id")!=GLOBAL:
        raise PermissionError("Global Volume identity differs")
    if provider.select_gpu([GPU_SKU])!=GPU_SKU:raise PermissionError("exact GPU stock differs")
    quote=price.quote_gpu(gpu_id=GPU_SKU,datacenter_id=REGION,cloud="SECURE")
    rate=quote.price_usd_per_hour+DISK_ALLOWANCE
    account=price.account()
    print("CTDE_GPU_STARTUP_PREFLIGHT="+json.dumps({"rate":str(rate),"balance":str(account.credit_balance_usd),
        "existing_hourly_usd":str(account.already_spending_usd_per_hour),"autopay":account.autopay_enabled,
        "required_balance":str((rate+account.already_spending_usd_per_hour)*Decimal(LEASE)/3600+Decimal(".05")),
        "scope":SCOPE}),flush=True)
    if quote.gpu_memory_gb!=96 or not funded(account,rate):raise PermissionError("GPU startup funding or SKU gate failed")
    return rate

def check(identity,pod,rate):
    if not identity.qualified(pod,region=REGION,sku=GPU_SKU,maximum_rate=rate,image=IMAGE):
        raise PermissionError("exact GPU startup placement differs")
    return pod

def verify_result(result,pid):
    if not (result.get("schema")=="anvil.gpu-startup-probe.v1" and result.get("pod_id")==pid
        and result.get("gpu_name")==GPU_SKU and result.get("vram_bytes",0)>=90*1024**3
        and result.get("compute_capability")==[12,0] and result.get("torch")=="2.8.0+cu128"
        and result.get("cuda")=="12.8" and result.get("bf16_cuda_probe") is True
        and result.get("global_mount_verified") is True
        and result.get("role")=="diagnosis" and result.get("model_id")=="mistralai/Ministral-3-3B-Reasoning-2512"
        and result.get("revision")=="4a36357c811bf511a7b625d132e12f22408aac91"
        and result.get("manifest_ref")=="sha256:8733d63099a9922863416cf50ad612cc3c3fcafd63404dc8c931f4cf92a63885"
        and result.get("registry_ref")=="sha256:b48e3bb7cdc7f397cbdfb99384786c0d4b9c81e5ef0d404df6575f5a34a01b7d"
        and result.get("staged_bytes")==7732479670 and result.get("staged_files")==12
        and result.get("source_hashes_verified") is True and result.get("local_index_verified") is True
        and result.get("model_loaded") is True and result.get("parameter_count",0)>0 and result.get("peak_cuda_bytes",0)>0
        and result.get("training") is False and result.get("optimizer_steps")==0 and result.get("persistent_model_writes") is False):
        raise PermissionError("GPU startup evidence differs")

def main(mode):
    for k,v in {"GITHUB_REPOSITORY":"kys928/Hephaestus","GITHUB_REF":"refs/heads/feature/anvil-integration",
        "GITHUB_ACTOR":"kys928","GITHUB_EVENT_NAME":"push","GITHUB_RUN_ATTEMPT":"1"}.items():
        if os.environ.get(k)!=v:raise PermissionError("fresh one-use activation required")
    marker=os.environ["GITHUB_SHA"]; identity=Identity(marker); box=mailbox(marker)
    with TemporaryDirectory() as tmp:
        provider=provider_for(REGION,Path(tmp)); known=set()
        if mode=="prime":
            predecessor(provider)
            if identity.discover(provider) or box.allocation_intent(PLAN):raise PermissionError("startup intent consumed")
            print("CTDE_GPU_STARTUP_WATCHDOG_READY=true",flush=True);return
        if mode=="watch":
            jobs=audit.read_json(audit.GITHUB+"/actions/runs/"+os.environ["GITHUB_RUN_ID"]+"/jobs",os.environ["GITHUB_TOKEN"])["jobs"]
            start=datetime.fromisoformat(next(j["started_at"] for j in jobs if j["name"]=="watchdog" and j["status"]=="in_progress").replace("Z","+00:00"))
            try:
                while now()<start+timedelta(seconds=LEASE-CLEANUP):
                    rows=identity._known_live(provider,known)
                    intent=box.allocation_intent(PLAN)
                    if rows:
                        if len(rows)!=1 or not intent or intent["activation"]!=marker:raise PermissionError("unexpected GPU startup resource")
                        check(identity,rows[0],Decimal(intent["rate"]))
                        if now()>=datetime.fromisoformat(intent["deadline"]):identity.cleanup(provider,known_ids=known)
                    try:terminal=box.read_message("terminal-request")
                    except FileNotFoundError:terminal=None
                    if terminal and terminal.get("cleanup") is True:
                        known.update(terminal["known"]);break
                    time.sleep(2)
            finally:
                clean=identity.cleanup(provider,known_ids=known)
                result={"activation":marker,"plan_ref":PLAN,"cleanup":clean,"known":sorted(known)}
                box.publish_message("terminal-review",result)
                print("CTDE_GPU_STARTUP_WATCHDOG="+json.dumps(result,sort_keys=True),flush=True)
            return
        if mode!="controller":raise ValueError("unknown mode")
        stage="preflight";started=now();failure=None;result=None;setup=None;gateway_seconds=None
        try:
            audit.WATCHDOG_FILE=WORKFLOW
            hard=audit.active_watchdog(marker,lease_seconds=LEASE)
            rate=preflight(provider)
            if identity.discover(provider) or box.allocation_intent(PLAN):raise PermissionError("startup intent consumed")
            deadline=min(hard-timedelta(seconds=CLEANUP),now()+timedelta(seconds=STARTUP))
            if (deadline-now()).total_seconds()<180:raise TimeoutError("insufficient remaining startup window")
            token=token_hex(32);print("::add-mask::"+token,flush=True)
            certificate,tls=new_session_tls(deadline);print("::add-mask::"+tls["ANVIL_TLS_KEY_B64"],flush=True)
            body=request_body(marker,token,tls,deadline)
            validate_create_mounts(body)
            # Validate the exact submitted shape, including adapter-added identity fields;
            # only dummy values are needed and no credentials leave the controller.
            fixture={**body,"name":identity.name,"env":{**body["env"],"HEPHAESTUS_OPERATION_ID":identity.operation_id,
                "HEPHAESTUS_REQUEST_SHA256":"a"*64}}
            fixture["env"]={k:"fixture" for k in fixture["env"]}
            verify_schema(fixture)
            if (deadline-now()).total_seconds()<170:raise TimeoutError("insufficient window after schema verification")
            box.consume_allocation(PLAN,{"schema":"anvil.first-live-allocation-intent.v1","plan_ref":PLAN,"activation":marker,
                "placement":SCOPE,"rate":str(rate),"deadline":deadline.isoformat()})
            stage="create";allocated=now()
            response=provider._create_pod(body,operation_id=marker,gpu_type_ids=[GPU_SKU])
            pid=response["id"]
            if not re.fullmatch(r"[A-Za-z0-9]{4,40}",pid):raise PermissionError("invalid pod ID")
            known.add(pid);print("CTDE_GPU_STARTUP_POD="+pid,flush=True)
            def read():return check(identity,provider.get_pod(pid),rate)
            read()
            client=DirectAnvilGatewayClient(pid,token,deadline,certificate,read)
            stage="gateway_health";previous=None
            while now()<deadline:
                h=health_probe(client)
                if h!=previous:print("CTDE_GPU_STARTUP_HEALTH="+json.dumps(h),flush=True);previous=h
                if h["reason"]=="ready":break
                time.sleep(2)
            else:raise TimeoutError("GPU gateway health unavailable")
            ready=now();gateway_seconds=(ready-allocated).total_seconds()
            stage="baked_setup"
            setup=client.execute_setup(b"{}",deadline=deadline)
            if setup!={"source_sha256":SOURCE,"lock_sha256":LOCK,"setup_payload_sha256":MANIFEST}:raise PermissionError("baked setup differs")
            print("CTDE_GPU_BAKED_SETUP="+json.dumps({"verified":True,"gateway_seconds":gateway_seconds,
                "setup_seconds":(now()-ready).total_seconds()}),flush=True)
            stage="cuda_model_probe"
            probe=client.execute("qualify",b"{}")
            verify_result(probe,pid)
            if now()>=deadline:raise TimeoutError("probe deadline exceeded")
            result={**probe,"actual_image_start":True,"setup_verified":True,"gateway_ready_seconds":gateway_seconds,
                "startup_total_seconds":(now()-allocated).total_seconds(),"image":IMAGE,"amd64":CHILD}
            print("CTDE_GPU_STARTUP_RESULT="+json.dumps(result,sort_keys=True),flush=True)
        except Exception as e:
            failure={"stage":stage,"type":type(e).__name__}
            if isinstance(e,RunPodApiError) and e.status_code is not None:failure["http_status"]=e.status_code
            if isinstance(e,WorkerOperationFailure):failure["worker"]=e.diagnostic
            print("CTDE_GPU_STARTUP_FAILURE="+json.dumps(failure),flush=True)
        finally:
            clean=identity.cleanup(provider,known_ids=known)
            terminal={"activation":marker,"plan_ref":PLAN,"known":sorted(known),"cleanup":clean,"failure":failure,
                "result":result,"baked_setup_verified":setup=={"source_sha256":SOURCE,"lock_sha256":LOCK,"setup_payload_sha256":MANIFEST},
                "gateway_ready_seconds":gateway_seconds,"elapsed_seconds":(now()-started).total_seconds(),"scope":SCOPE}
            box.publish_message("terminal-request",terminal)
            print("CTDE_GPU_STARTUP_TERMINAL="+json.dumps(terminal,sort_keys=True),flush=True)
            (Path(os.environ["RUNNER_TEMP"])/"gpu-startup.json").write_bytes(canonical_bytes(terminal))
        if failure or not clean:raise SystemExit(1)
if __name__=="__main__":main(sys.argv[1])
