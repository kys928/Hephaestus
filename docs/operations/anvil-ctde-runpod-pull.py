"""One requested CPU-only dedicated image pull; no training or Global storage mount."""
import json,os,re,sys,time
from pathlib import Path
from tempfile import TemporaryDirectory
from datetime import datetime,timedelta,timezone
from decimal import Decimal
from secrets import token_hex
from hashlib import sha256
import anvil_global_audit_control as audit
from anvil_ctde_sequential_control import provider_for,mailbox,no_previous_pod
from anvil_ctde_registry import verify_public_image
from hephaestus.schemas.anvil_ctde import digest
from hephaestus.storage.verified import canonical_bytes
from hephaestus.providers.runpod.anvil_live_lease import AnvilPodIdentity
from hephaestus.providers.runpod.anvil_live_startup import health_probe,CPU_CONTROL_ENV_KEYS
from hephaestus.providers.runpod.anvil_live_transport import DirectAnvilGatewayClient,new_session_tls
from hephaestus.providers.runpod.cost_intelligence import ReadOnlyRunPodPricing,usd
from hephaestus.providers.runpod.execution import no_pod_mounts,validate_create_mounts,RunPodApiError

IMAGE="ghcr.io/kys928/hephaestus-anvil-runtime@sha256:4139cb94be35babbc132668338c2f2c37a4e72087fe5e2cfb263e79c9dea4029"
CHILD="sha256:240f3380163a6c1e225e9009cfe5fe34c3fe94f2520446d47e59222bcd9b974f"
MANIFEST="0d4c0aef94c8cfabceb7dbec78760376fc9a79841641f8de3d2e5004c570ae52"
SOURCE="7e47a3a767737557c5605db5760b46801f2cbeeff0a1d6c4e004cd682a85e1c8"
LOCK="01dd1ff5af4241ac9b6f97f02009dcf21f30836fb3fa1687576eeece96d93c92"
BASE="hephaestus-anvil-image-pull"
REGION="EU-CZ-1";LEASE=600;MAX_RATE=Decimal(".15");DISK_ALLOWANCE=Decimal(".01")
SCOPE={"schema":"anvil.cpu.image-pull.v1","campaign":"20261208-dedicated-pull-01","image":IMAGE,
       "amd64":CHILD,"manifest":MANIFEST,"region":REGION,"cpu":"cpu3c","vcpus":2,
       "disk":5,"lease_seconds":LEASE,"maximum_usd":"0.025","maximum_pods":1,
       "gpu":False,"global_mount":False,"training":False}
PLAN=digest(SCOPE)
# Original plan and activation remain immutable forensic references.
PRIOR_ACTIVATION="041041cd23366d76dc362d7c027919d2b074ce05"
STARTUP_SCOPE={**SCOPE,"campaign":"20261208-dedicated-startup-02"}
STARTUP_PLAN=digest(STARTUP_SCOPE)
STARTUP_WORKFLOW="anvil-ctde-cpu-startup-02.yml"
def now():return datetime.now(timezone.utc)
class Identity(AnvilPodIdentity):
    @property
    def name(self):return BASE+"-"+self.operation_id[:32]

def check(identity,pod):
    identity.owned(pod);cpu=pod.get("cpu") or {}
    if not (cpu.get("id")=="cpu3c" and cpu.get("vcpuCount")==2 and not pod.get("gpu")
        and pod.get("dataCenterId")==REGION and pod.get("cloud")=="SECURE"
        and pod.get("image")==IMAGE and pod.get("disk")==5 and no_pod_mounts(pod.get("mounts"))
        and 0<usd(pod.get("costPerHr",pod.get("cost")))<=MAX_RATE-DISK_ALLOWANCE):
        raise PermissionError("pull-only CPU placement differs")
    return pod

def preflight(provider):
    require_previous_cleanup(provider)
    registry=verify_public_image(IMAGE)
    if registry["amd64_manifest_digest"]!=CHILD:raise PermissionError("AMD64 manifest differs")
    price=ReadOnlyRunPodPricing(bearer_token=os.environ["RUNPOD_API_KEY"])
    account=price.account()
    status,doc=provider._request("GET","catalog/cpus?include=AVAILABILITY&product=POD")
    rows=doc.get("cpus",[]) if isinstance(doc,dict) else doc
    hits=[r for r in rows if r.get("id")=="cpu3c"]
    if status!=200 or len(hits)!=1:raise PermissionError("CPU SKU not available")
    row=hits[0]
    if not any(r.get("id")==REGION and r.get("availability") in ("HIGH","MEDIUM","LOW") for r in row["dataCenters"]):
        raise PermissionError("CPU region not available")
    rate=usd(row["price"]["securePerVcpu"])*2+DISK_ALLOWANCE
    if not (not account.autopay_enabled and 0<rate<=MAX_RATE
        and account.credit_balance_usd>=(rate+account.already_spending_usd_per_hour)*Decimal(LEASE)/3600+Decimal(".05")):
        raise PermissionError("prepaid pull-only funding gate failed")
    print("CTDE_CPU_PULL_PREFLIGHT="+json.dumps({"rate":str(rate),"balance":str(account.credit_balance_usd),"scope":STARTUP_SCOPE}),flush=True)

def require_previous_cleanup(provider):
    no_previous_pod(provider)
    previous=mailbox(PRIOR_ACTIVATION)
    intent=previous.allocation_intent(PLAN)
    terminal=previous.read_message("terminal-request")
    review=previous.read_message("terminal-review")
    if not (intent and intent.get("activation")==PRIOR_ACTIVATION
            and terminal.get("activation")==review.get("activation")==PRIOR_ACTIVATION
            and terminal.get("plan_ref")==review.get("plan_ref")==PLAN
            and terminal.get("cleanup") is True and review.get("cleanup") is True
            and not terminal.get("known") and not review.get("known")):
        raise PermissionError("prior rejected allocation not reconciled")
    if Identity(PRIOR_ACTIVATION).discover(provider) or any(
        str(row.get("name","")).startswith(BASE+"-") for row in provider.list_pods()
    ):
        raise PermissionError("previous or competing image-pull Pod exists")

def main(mode):
    for k,v in {"GITHUB_REPOSITORY":"kys928/Hephaestus","GITHUB_REF":"refs/heads/feature/anvil-integration",
        "GITHUB_ACTOR":"kys928","GITHUB_EVENT_NAME":"push","GITHUB_RUN_ATTEMPT":"1"}.items():
        if os.environ.get(k)!=v:raise PermissionError("fresh one-use activation required")
    marker=os.environ["GITHUB_SHA"];identity=Identity(marker);box=mailbox(marker)
    with TemporaryDirectory() as tmp:
        provider=provider_for(REGION,Path(tmp));known=set()
        if mode=="prime":
            require_previous_cleanup(provider)
            if identity.discover(provider) or box.allocation_intent(STARTUP_PLAN):raise PermissionError("pull intent consumed")
            print("CTDE_PULL_WATCHDOG_READY=true",flush=True);return
        if mode=="watch":
            jobs=audit.read_json(audit.GITHUB+"/actions/runs/"+os.environ["GITHUB_RUN_ID"]+"/jobs",os.environ["GITHUB_TOKEN"])["jobs"]
            start=datetime.fromisoformat(next(j["started_at"] for j in jobs if j["name"]=="watchdog" and j["status"]=="in_progress").replace("Z","+00:00"))
            try:
                while now()<start+timedelta(seconds=LEASE-60):
                    rows=identity._known_live(provider,known)
                    if rows:
                        if len(rows)!=1 or not box.allocation_intent(STARTUP_PLAN):raise PermissionError("unexpected pull-only resource")
                        check(identity,rows[0])
                    try:terminal=box.read_message("terminal-request")
                    except FileNotFoundError:terminal=None
                    if terminal and terminal.get("cleanup") is True:
                        known.update(terminal["known"]);break
                    intent=box.allocation_intent(STARTUP_PLAN)
                    if intent and now()>=datetime.fromisoformat(intent["deadline"]) and rows:
                        identity.cleanup(provider,known_ids=known)
                    time.sleep(3)
            finally:
                clean=identity.cleanup(provider,known_ids=known)
                result={"activation":marker,"plan_ref":STARTUP_PLAN,"cleanup":clean,"known":sorted(known)}
                box.publish_message("terminal-review",result)
                print("CTDE_CPU_PULL_WATCHDOG="+json.dumps(result,sort_keys=True),flush=True)
            return
        if mode!="controller":raise ValueError("unknown mode")
        failure=None;result=None;stage="preflight";started=now()
        try:
            audit.WATCHDOG_FILE=STARTUP_WORKFLOW
            hard=audit.active_watchdog(marker,lease_seconds=LEASE)
            preflight(provider)
            if identity.discover(provider) or box.allocation_intent(STARTUP_PLAN):raise PermissionError("pull intent consumed")
            deadline=min(hard-timedelta(seconds=90),now()+timedelta(seconds=300))
            if (deadline-now()).total_seconds()<180:raise TimeoutError("insufficient pull window")
            token=token_hex(32);print("::add-mask::"+token,flush=True)
            certificate,tls=new_session_tls(deadline);print("::add-mask::"+tls["ANVIL_TLS_KEY_B64"],flush=True)
            body={"name":BASE,"cpu":{"id":"cpu3c","vcpuCount":2},"cloud":"SECURE","dataCenterIds":[REGION],
                "image":IMAGE,"disk":5,"ports":["8787/tcp"],
                "entrypoint":["python","-u"],"cmd":["/opt/anvil-runtime/source/scripts/anvil_live_pod_gateway.py"],
                "env":{**tls,**{k:"" for k in CPU_CONTROL_ENV_KEYS},"ANVIL_LIVE_ACTIVATION":marker,
                "ANVIL_CTDE_QUALIFICATION":"sequential-runtime-v1","ANVIL_PREBUILT_RUNTIME":"1","ANVIL_LIVE_TOKEN":token,
                "ANVIL_DEADLINE_UTC":deadline.isoformat(),"ANVIL_SETUP_DEADLINE_UTC":deadline.isoformat(),
                "ANVIL_SOURCE_SHA256":SOURCE,"ANVIL_PACKAGE_LOCK_SHA256":LOCK,"ANVIL_SETUP_PAYLOAD_SHA256":MANIFEST}}
            validate_create_mounts(body)
            box.consume_allocation(STARTUP_PLAN,{"schema":"anvil.first-live-allocation-intent.v1","plan_ref":STARTUP_PLAN,"activation":marker,
                "placement":STARTUP_SCOPE,"deadline":deadline.isoformat()})
            stage="create";allocated=now()
            response=provider._create_pod(body,operation_id=marker)
            pid=response["id"]
            if not re.fullmatch(r"[A-Za-z0-9]{4,40}",pid):raise PermissionError("invalid pod ID")
            known.add(pid);print("CTDE_CPU_PULL_POD="+pid,flush=True)
            def read():return check(identity,provider.get_pod(pid))
            read()
            client=DirectAnvilGatewayClient(pid,token,deadline,certificate,read)
            stage="image_pull_health"
            previous=None
            while now()<deadline:
                h=health_probe(client)
                if h!=previous:print("CTDE_CPU_PULL_HEALTH="+json.dumps(h),flush=True);previous=h
                if h["reason"]=="ready":break
                time.sleep(2)
            else:raise TimeoutError("image did not reach gateway")
            ready=now()
            stage="baked_setup"
            receipt=client.execute_setup(b"{}",deadline=deadline)
            if receipt!={"source_sha256":SOURCE,"lock_sha256":LOCK,"setup_payload_sha256":MANIFEST}:
                raise PermissionError("baked runtime receipt differs")
            result={"image":IMAGE,"amd64":CHILD,"pod_id":pid,"provider":"runpod_cpu",
                "actual_image_start":True,"setup_verified":True,"gateway_ready_seconds":(ready-allocated).total_seconds(),
                "setup_seconds":(now()-ready).total_seconds(),"gpu":False,"training":False}
            print("CTDE_RUNPOD_IMAGE_PULL="+json.dumps(result,sort_keys=True),flush=True)
        except Exception as exc:
            failure={"stage":stage,"type":type(exc).__name__}
            if isinstance(exc,RunPodApiError) and exc.status_code is not None:
                failure["http_status"]=exc.status_code
            print("CTDE_CPU_PULL_FAILURE="+json.dumps(failure),flush=True)
        finally:
            clean=identity.cleanup(provider,known_ids=known)
            terminal={"activation":marker,"plan_ref":STARTUP_PLAN,"known":sorted(known),"cleanup":clean,
                "failure":failure,"result":result,"elapsed_seconds":(now()-started).total_seconds(),"scope":STARTUP_SCOPE}
            box.publish_message("terminal-request",terminal)
            print("CTDE_CPU_PULL_TERMINAL="+json.dumps(terminal,sort_keys=True),flush=True)
            (Path(os.environ["RUNNER_TEMP"])/"runpod-image-pull.json").write_bytes(canonical_bytes(terminal))
        if failure or not clean:raise SystemExit(1)
if __name__=="__main__":main(sys.argv[1])
