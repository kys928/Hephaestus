"""One bounded five-specialist sequential qualification; no promotion or protected evaluation."""
from datetime import datetime,timedelta,timezone
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from io import BytesIO
from secrets import token_hex
import gzip,json,os,re,subprocess,sys,tarfile,time
from base64 import b64encode
from urllib.error import URLError
from urllib.request import urlopen
import anvil_global_audit_control as audit
from anvil_live_pod_gateway import make_prebuilt_payload
from anvil_ctde_observe import LiveObserver
from anvil_ctde_sequential_evidence import RETENTION,RETAINED,retained_scope,validate_export_receipt
from hephaestus.infrastructure.secrets import EnvironmentSecretsProvider
from hephaestus.providers.runpod.anvil_ctde_sequential_lease import (
    SequentialPodIdentity,BASE_NAME,GPU_COUNT,DISK_GB,DISK_ALLOWANCE,LEASE_SECONDS,MAX_COST,MAX_RATE,GPU_SKU,REGION_POLICY,RETAINED_SHORT_LEASE_SECONDS,STARTUP_SECONDS,dedicated_image,fundable)
from hephaestus.providers.runpod.anvil_hardware import valid_region
from concurrent.futures import ThreadPoolExecutor
from hephaestus.providers.runpod.anvil_live_lease import GLOBAL,REGIONAL,IMAGE,CLEANUP_RESERVE_SECONDS
from hephaestus.providers.runpod.anvil_live_retention import AnvilRetainedWriter
from hephaestus.providers.runpod.anvil_live_startup import gateway_launch,health_probe
from hephaestus.providers.runpod.anvil_live_transport import DirectAnvilGatewayClient,new_session_tls
from hephaestus.providers.runpod.config import RunPodConfig
from hephaestus.providers.runpod.cost_intelligence import ReadOnlyRunPodPricing,usd
from hephaestus.providers.runpod.execution import RunPodExecutionAdapter,RunPodApiError,validate_create_mounts
from hephaestus.providers.runpod.global_volume import GlobalVolumeConfig
from hephaestus.providers.runpod.storage import RunPodNetworkVolumeStorage
from hephaestus.storage.filesystem import FileSystemArtifactStore
from hephaestus.storage.verified import canonical_bytes,read_verified_json
from hephaestus.schemas.anvil_ctde import digest
from hephaestus.training.anvil_role_replay import SOURCE_COMMIT,BUILDER_PATH,RUNNER_PATH,BUILDER_BLOB,RUNNER_BLOB,_source

ROOT=Path(__file__).resolve().parents[1]
LAUNCH=ROOT/"configs/research/anvil_ctde_sequential_launch.json"
SOURCE_PATHS=("src","scripts","configs/models","configs/research/anvil_runtime_image_qualification.json",
              "configs/research/anvil_ctde_acceptance.json","requirements-anvil-live.lock",
              "requirements-anvil-constrained-cpu.lock","docs/evidence/role-model-stack-v1/certification.json")
WATCHDOG="anvil-ctde-retained-training-20261209.yml"
QUALIFICATION_WORKFLOW=".github/workflows/integration-151-r10-runtime-cpu.yml"
QUALIFICATION_JOB="anvil-retained-training-readiness"
CANDIDATE=ROOT/"configs/research/anvil_ctde_retained_launch_candidate.json"
STARTUP_EVIDENCE="docs/evidence/anvil-ctde-blackwell-startup-20261208/frozen-result.json"
STARTUP_FREEZE="97d9c937e464024abd64d5a4f867c96394634a8a"
STARTUP_ACTIVATION="03d08885afd2b95eb61d82cd72ffe2128927193d"
STARTUP_PLAN="sha256:8cdc0f827f85f54102d76325068a9064cb2fc9e8c49c3f7533aafc8dc9fb6d83"
STARTUP_OBSERVED_REGION="EU-CZ-1"
APPROVED_REGIONS=("EU-CZ-1","EUR-IS-1","EUR-IS-2")
BAKED_SOURCE="c58d9f4b3050381513715591aa0d53307b0cdb5b"
OPPORTUNITY_IMAGE_RUN=48407282574
OPPORTUNITY_IMAGE_BUILD_JOB=148679392307
OPPORTUNITY_IMAGE_PULL_JOB=148681779105
OPPORTUNITY_REF="sha256:bd99b62b5b63d9d70493939206cf908623220fb5b17d6e3b55e0470adaf17eec"
OPPORTUNITY_IMAGE="ghcr.io/kys928/hephaestus-anvil-runtime@sha256:0080b5d24f1ec3014acf650b71322a4ee5a939be044eca5264f510a076479da5"
OPPORTUNITY_AMD64="sha256:ea0862e58fea453669b3111d557c5b5f8a3b39277bae2a802b6d29622738eecf"
OPPORTUNITY_MANIFEST="4dde94a80c0257b9655c81699bc266e037af29b4dcaa4c6faed53b36a086427e"
STARTUP_IMAGE="ghcr.io/kys928/hephaestus-anvil-runtime@sha256:4139cb94be35babbc132668338c2f2c37a4e72087fe5e2cfb263e79c9dea4029"
STARTUP_AMD64="sha256:240f3380163a6c1e225e9009cfe5fe34c3fe94f2520446d47e59222bcd9b974f"
STARTUP_MANIFEST="0d4c0aef94c8cfabceb7dbec78760376fc9a79841641f8de3d2e5004c570ae52"
ROLE_FAILURE_EVIDENCE="docs/evidence/anvil-ctde-role-exposure-20261209/frozen-result.json"
ROLE_FAILURE_FREEZE="daa81ec4064dabc5a7fb936310e9dfd688598c02"
ROLE_FAILURE_ACTIVATION="c88abe8753f5116e29978efa481acfc49704c46b"
ROLE_FAILURE_PLAN="sha256:ac88a7897c58de73402c67a3ddbf9273878717af2e1e1bb397ba66a04a2ab47a"
ROLE_FAILURE_POD="d0nm59mopo9x1y"
QUALIFICATION_PATHS=(*SOURCE_PATHS,str(CANDIDATE.relative_to(ROOT)),STARTUP_EVIDENCE,ROLE_FAILURE_EVIDENCE,
    QUALIFICATION_WORKFLOW,"docs/operations/anvil-ctde-retained-training-20261209.yml",
    "docs/operations/anvil-ctde-training-readiness.py","tests/test_anvil_ctde_training_readiness.py")
PRIOR_POD="olthatsslcrsh4"
PRIOR_CAPACITY_ACTIVATION="614f159349c6dfdef2870a35af375dec06accc64"
PRIOR_CAPACITY_PLAN="sha256:57d74542f59d5b5ace423a983aeb8cc3d671db8782ef7e47dff89ccbe9ef425a"
CAPACITY_WAIT_SECONDS=600
CAPACITY_POLL_SECONDS=3
MIN_EXECUTION_SECONDS=5400
ALLOCATION_MARGIN_SECONDS=15

def now():return datetime.now(timezone.utc)
def load_launch():
    if any(os.environ.get(k)!=v for k,v in {
        "GITHUB_REPOSITORY":"kys928/Hephaestus","GITHUB_REF":"refs/heads/feature/anvil-integration",
        "GITHUB_ACTOR":"kys928","GITHUB_EVENT_NAME":"push","GITHUB_RUN_ATTEMPT":"1"}.items()):
        raise PermissionError("fresh operator activation required")
    return validate_launch_record(json.loads(LAUNCH.read_bytes()))

def validate_launch_record(x):
    candidate=json.loads(CANDIDATE.read_bytes());expected=candidate["launch"]
    if (candidate.get("status")!="prepared_not_authorized" or candidate.get("activation_authorized") is not False
        or candidate.get("persistent_storage_approved") is not False
        or set(x)!=set(expected)|{"activation_authorized","persistent_storage_approved","qualified_source","cpu_run_id"}
        or any(x.get(k)!=v for k,v in expected.items())
        or x.get("activation_authorized") is not True or x.get("persistent_storage_approved") is not True):
        raise PermissionError("fresh explicit compute and storage approval for exact prepared candidate required")
    if (x.get("schema")!="anvil.ctde-sequential-launch.v1"
        or x.get("scope") not in ("disposable_one_real_cooperative_round_all_five","retained_exploratory_one_round_all_five")
        or x.get("region_policy")!=REGION_POLICY or x.get("approved_regions")!=list(APPROVED_REGIONS) or Decimal(x["maximum_rate_usd"])!=MAX_RATE
        or x.get("vram_gb")!=96
        or x.get("maximum_pods")!=1 or x.get("gpu_count")!=GPU_COUNT
        or x.get("sku")!=GPU_SKU or x.get("lease_seconds") not in (LEASE_SECONDS,RETAINED_SHORT_LEASE_SECONDS)
        or Decimal(x["maximum_usd"])!=MAX_COST or x.get("disk_gb")!=DISK_GB
        or x.get("protected_evaluation") is not False or x.get("production_promotion") is not False
        or not re.fullmatch(r"[a-f0-9]{64}",x["overlay_sha256"])
        or not re.fullmatch(r"[a-f0-9]{40}",x["qualified_source"])
        or type(x["cpu_run_id"]) is not int):
        raise PermissionError("qualification authorization changed")
    if x["scope"]=="retained_exploratory_one_round_all_five":
        retained_scope(x["worker"])
        if (not dedicated_image(x.get("runtime_image")) or not re.fullmatch(r"[a-f0-9]{64}",x.get("runtime_manifest_sha256",""))
            or not re.fullmatch(r"[a-f0-9]{40}",x.get("image_source",""))
            or type(x.get("image_build_run_id")) is not int
            or not re.fullmatch(r"sha256:[a-f0-9]{64}",x.get("runtime_amd64_digest",""))):
            raise PermissionError("dedicated digest-pinned runtime required")
        if x.get("persistent_storage_approved") is not True or x.get("maximum_persistent_bytes")!=RETAINED["maximum_export_bytes"]:
            raise PermissionError("separate persistent storage authorization required")
    elif x.get("lease_seconds")!=LEASE_SECONDS or x["worker"].get("retention")!=RETENTION or "export" in x["worker"]:
        raise PermissionError("disposable evidence retention differs")
    if (x["worker"]["campaign"].get("epochs")!=1 or x["worker"]["campaign"].get("episodes_per_role")!=1
        or x["worker"].get("opportunity_protocol_ref")!=OPPORTUNITY_REF
        or x["scope"]!="retained_exploratory_one_round_all_five"):
        raise PermissionError("exact retained role-opportunity one-round scope required")
    return x

def provider_for(region,root):
    return RunPodExecutionAdapter(RunPodConfig(region,REGIONAL,
       "https://s3api-eu-cz-1.runpod.io","https://api.runpod.io/v2"),EnvironmentSecretsProvider(),state_root=root)

def mailbox(marker):
    config=RunPodConfig("EU-CZ-1",REGIONAL,"https://s3api-eu-cz-1.runpod.io","https://api.runpod.io/v2")
    storage=RunPodNetworkVolumeStorage.from_boto3(config,EnvironmentSecretsProvider())
    storage.head_volume()
    return AnvilRetainedWriter(storage.client,REGIONAL,marker)

def verify_baked_source_delta(x,target="HEAD"):
    if (x["image_source"]!=BAKED_SOURCE or x["image_build_run_id"]!=OPPORTUNITY_IMAGE_RUN
        or x["image_pull_run_id"]!=OPPORTUNITY_IMAGE_RUN or x["runtime_image"]!=OPPORTUNITY_IMAGE
        or x["runtime_amd64_digest"]!=OPPORTUNITY_AMD64 or x["runtime_manifest_sha256"]!=OPPORTUNITY_MANIFEST):
        raise PermissionError("opportunity image provenance differs")
    changed=set(subprocess.check_output(["git","diff","--name-only",BAKED_SOURCE,target,"--",*SOURCE_PATHS],cwd=ROOT,text=True).splitlines())
    if changed!={"scripts/anvil_ctde_sequential_control.py"}:
        raise PermissionError("unreviewed baked worker source change")
    return sorted(changed)

def verify_frozen_startup(x):
    subprocess.run(["git","diff","--quiet",STARTUP_FREEZE,"HEAD","--",STARTUP_EVIDENCE],cwd=ROOT,check=True)
    evidence=json.loads((ROOT/STARTUP_EVIDENCE).read_bytes());t=evidence["controller"];w=evidence["watchdog"];r=t["result"]
    if not (t["activation"]==w["activation"]==STARTUP_ACTIVATION and t["plan_ref"]==w["plan_ref"]==STARTUP_PLAN
        and t["failure"] is None and t["cleanup"] is True and w["cleanup"] is True
        and t["known"]==w["known"]==["d7bltlnxvddk17"] and r["pod_id"]==t["known"][0]
        and t["scope"]["region"]==STARTUP_OBSERVED_REGION and r["image"]==STARTUP_IMAGE
        and r["amd64"]==STARTUP_AMD64 and t["scope"]["runtime_manifest"]==STARTUP_MANIFEST
        and r["gpu_name"]==x["sku"] and r["compute_capability"]==[12,0] and r["cuda"]=="12.8"
        and r["bf16_cuda_probe"] is True and r["model_loaded"] is True and r["global_mount_verified"] is True
        and r["source_hashes_verified"] is True and r["local_index_verified"] is True
        and r["full_training_host_ram_gate"] is True and r["full_training_scratch_gate"] is True
        and r["registry_ref"]==x["worker"]["registry_ref"] and r["manifest_ref"]==x["worker"]["model_manifest_ref"]
        and r["startup_total_seconds"]<=STARTUP_SECONDS and r["optimizer_steps"]==0 and r["training"] is False):
        raise PermissionError("frozen actual GPU startup evidence differs")
    return evidence

def verify_startup_predecessor(x):
    evidence=verify_frozen_startup(x);prior=mailbox(STARTUP_ACTIVATION)
    intent=prior.allocation_intent(STARTUP_PLAN)
    if not (intent and intent["activation"]==STARTUP_ACTIVATION and intent["plan_ref"]==STARTUP_PLAN
        and prior.read_message("terminal-request")==evidence["controller"]
        and prior.read_message("terminal-review")==evidence["watchdog"]):
        raise PermissionError("actual startup predecessor not independently reconciled")

def verify_role_failure_evidence():
    subprocess.run(["git","diff","--quiet",ROLE_FAILURE_FREEZE,"HEAD","--",ROLE_FAILURE_EVIDENCE],cwd=ROOT,check=True)
    evidence=json.loads((ROOT/ROLE_FAILURE_EVIDENCE).read_bytes());t=evidence["controller"];w=evidence["watchdog"]
    if not (evidence["run_id"]==48326486891 and evidence["activation"]==t["activation"]==w["activation"]==ROLE_FAILURE_ACTIVATION
        and t["plan_ref"]==w["plan_ref"]==ROLE_FAILURE_PLAN and t["known_pod_ids"]==w["known_pod_ids"]==[ROLE_FAILURE_POD]
        and t["primary_cleanup_confirmed"] is True and w["independent_cleanup_confirmed"] is True and w["terminal_observed"] is True
        and t["failure"]["stage"]=="real_cooperative_round" and t["receipt_ref"] is None
        and evidence["actual_actor_optimizer_updates"]==0 and evidence["scientific_claim"] is False):
        raise PermissionError("prior consumed role-exposure failure differs")
    return evidence

def verify_role_failure_predecessor():
    evidence=verify_role_failure_evidence();prior=mailbox(ROLE_FAILURE_ACTIVATION)
    intent=prior.allocation_intent(ROLE_FAILURE_PLAN)
    scope=validate_intent(intent,SequentialPodIdentity(ROLE_FAILURE_ACTIVATION),ROLE_FAILURE_PLAN,
        image=STARTUP_IMAGE,approved_regions=APPROVED_REGIONS)
    if not (scope["region"]=="EUR-IS-1" and intent["setup_payload_sha256"]==STARTUP_MANIFEST
        and prior.read_message("runtime")=={"activation":ROLE_FAILURE_ACTIVATION,"plan_ref":ROLE_FAILURE_PLAN,"pod_id":ROLE_FAILURE_POD}
        and prior.read_message("terminal-request")==evidence["controller"]
        and prior.read_message("terminal-review")==evidence["watchdog"]):
        raise PermissionError("prior paid attempt not independently reconciled")

def verify_historical_runs(x,token):
    for rid,source,path in ((OPPORTUNITY_IMAGE_RUN,BAKED_SOURCE,QUALIFICATION_WORKFLOW),
        (48180024505,STARTUP_FREEZE,".github/workflows/anvil-ctde-gpu-startup-success-readback.yml")):
        run=audit.read_json(audit.GITHUB+"/actions/runs/"+str(rid),token)
        if run.get("conclusion")!="success" or run.get("head_sha")!=source or run.get("path")!=path:
            raise PermissionError("historical exact-source evidence differs")
        if rid==OPPORTUNITY_IMAGE_RUN and (run.get("head_branch")!="research/anvil-role-opportunity-20261209" or run.get("event")!="push"):
            raise PermissionError("opportunity image branch differs")
    jobs=audit.read_json(audit.GITHUB+"/actions/runs/"+str(OPPORTUNITY_IMAGE_RUN)+"/jobs",token)["jobs"]
    required={OPPORTUNITY_IMAGE_BUILD_JOB:"anvil-opportunity-image-build",OPPORTUNITY_IMAGE_PULL_JOB:"anvil-opportunity-image-pull"}
    if {j["id"]:j["name"] for j in jobs if j["id"] in required and j["conclusion"]=="success"}!=required:
        raise PermissionError("separate exact image build and full-pull jobs not successful")

def require_source(x):
    token=os.environ["GITHUB_TOKEN"]
    run=audit.read_json(audit.GITHUB+"/actions/runs/"+str(x["cpu_run_id"]),token)
    if (run.get("conclusion")!="success" or run.get("head_sha")!=x["qualified_source"] or run.get("path")!=QUALIFICATION_WORKFLOW
        or run.get("head_branch")!="feature/anvil-integration" or run.get("event")!="push"):
        raise PermissionError("required exact-source successful qualification absent")
    jobs=audit.read_json(audit.GITHUB+"/actions/runs/"+str(x["cpu_run_id"])+"/jobs",token)["jobs"]
    required={QUALIFICATION_JOB,"integrity-and-activation-boundaries","original-r10-full-cpu-regression"}
    if {j["name"] for j in jobs if j["conclusion"]=="success"}!=required or len(jobs)!=len(required):
        raise PermissionError("complete exact-source qualification absent")
    active=ROOT/".github/workflows"/WATCHDOG
    template=ROOT/"docs/operations"/WATCHDOG
    if active.read_bytes()!=template.read_bytes():
        raise PermissionError("active workflow differs from qualified template")
    subprocess.run(["git","diff","--quiet",x["qualified_source"],"HEAD","--",*QUALIFICATION_PATHS],cwd=ROOT,check=True)
    verify_historical_runs(x,token)
    verify_baked_source_delta(x)
    verify_frozen_startup(x)
    verify_role_failure_evidence()
    if subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()!=os.environ["GITHUB_SHA"]:
        raise PermissionError("checkout differs from activation")

def load_image_receipt(x):
    path=Path(os.environ["CTDE_IMAGE_RECEIPT"])
    if path.stat().st_size>16384:raise PermissionError("runtime image receipt exceeds bound")
    row=json.loads(path.read_bytes());manifest=row["runtime_manifest"]
    if (row.get("schema")!="anvil.ctde-runtime-image-receipt.v1" or row.get("image")!=x["runtime_image"]
        or row.get("source_commit")!=x["image_source"] or row.get("registry_digest_verified") is not True or row.get("full_anonymous_pull_verified") is not True
        or row.get("anonymous_registry_verified") is not True or row.get("offline_setup_smoke_passed") is not True
        or row.get("full_pull_job_id")!=OPPORTUNITY_IMAGE_PULL_JOB
        or row.get("amd64_manifest_digest")!=x["runtime_amd64_digest"]
        or not dedicated_image(row["image"]) or row.get("runtime_manifest_sha256")!=x["runtime_manifest_sha256"]
        or sha256(canonical_bytes(manifest)).hexdigest()!=x["runtime_manifest_sha256"]
        or manifest.get("schema")!="anvil.ctde-baked-runtime.v1"
        or manifest.get("source_commit")!=x["image_source"]
        or not re.fullmatch(r"[a-f0-9]{64}",manifest.get("source_sha256",""))
        or manifest.get("overlay_sha256")!=x["overlay_sha256"]
        or manifest.get("lock_sha256")!=sha256((ROOT/"requirements-anvil-live.lock").read_bytes()).hexdigest()):
        raise PermissionError("qualified dedicated runtime receipt differs")
    return row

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
    for pod in (PRIOR_POD,"u77x59gzj3tcjh","6rlg2wzs10vgcu","ofzane1k6mck13","xmzzprccgi43z0","933ztk9tqrbdsh","m2jlx6dcgwg9db","w5sb6y5exo6nox","d7bltlnxvddk17","d0nm59mopo9x1y"):
        try:provider.get_pod(pod)
        except RunPodApiError as e:
            if e.status_code!=404:raise
        else:raise PermissionError("previous Anvil Pod remains active")
    if any(str(row.get("name","")).startswith(("hephaestus-anvil-ctde-","hephaestus-anvil-distributed-","hephaestus-anvil-image-pull-")) for row in provider.list_pods()):
        raise PermissionError("competing CTDE Pod remains")

def region_fence(approved_region=None,approved_regions=None):
    if approved_regions is None:
        if approved_region is not None and not valid_region(approved_region):raise PermissionError("invalid approved region")
        return None if approved_region is None else {approved_region}
    if approved_region is not None or not isinstance(approved_regions,(tuple,list)) or not approved_regions:
        raise PermissionError("ambiguous or empty region approval")
    if any(not valid_region(r) for r in approved_regions) or len(set(approved_regions))!=len(approved_regions):
        raise PermissionError("invalid approved regions")
    return set(approved_regions)

class NoAdmittedCapacity(RuntimeError):
    """All approved placements reported no usable stock; safe read-only retry."""


def placement(pricing=None,*,lease_seconds=LEASE_SECONDS,approved_region=None,approved_regions=None):
    fence=region_fence(approved_region,approved_regions)
    pricing=pricing or ReadOnlyRunPodPricing(bearer_token=os.environ["RUNPOD_API_KEY"])
    base="https://api.runpod.io/v2"
    if pricing._request(base+"/global-volumes/"+GLOBAL,"GET",None).get("id")!=GLOBAL:
        raise PermissionError("Global Volume identity differs")
    rows=pricing._request(base+"/catalog/datacenters","GET",None)
    rows=rows.get("dataCenters",rows.get("datacenters",[])) if isinstance(rows,dict) else rows
    regions=sorted({r["id"] for r in rows if valid_region(r.get("id"))})
    if fence is not None:regions=[r for r in regions if r in fence]
    if not regions:raise RuntimeError("no approved provider datacenter")
    def observe(region):
        try:
            row=pricing._request(base+"/catalog/datacenters/"+region+"?include=GPU_AVAILABILITY","GET",None)
            if row.get("id")!=region:return {"region":region,"error":"identity_mismatch"}
            hits=[q for q in row.get("gpuAvailability",[]) if q.get("id")==GPU_SKU and q.get("availability") in ("HIGH","MEDIUM","LOW")]
            if len(hits)!=1:return {"region":region,"stock":"UNAVAILABLE"}
            quote=pricing.quote_gpu(gpu_id=GPU_SKU,datacenter_id=region,cloud="SECURE")
            hourly=quote.price_usd_per_hour+DISK_ALLOWANCE
            if quote.gpu_memory_gb!=96 or not 0<hourly<=MAX_RATE:
                return {"region":region,"stock":hits[0]["availability"],"error":"quote_outside_scope"}
            return dict(region=region,stock=hits[0]["availability"],sku=GPU_SKU,
                        maximum_rate=str(hourly),vram_per_gpu_gb=96)
        except Exception as e:
            return {"region":region,"error":type(e).__name__}
    with ThreadPoolExecutor(max_workers=8) as pool:
        observed=list(pool.map(observe,regions))
    print("CTDE_REGION_CATALOG="+json.dumps(observed,sort_keys=True),flush=True)
    candidates=[r for r in observed if "maximum_rate" in r]
    candidates.sort(key=lambda r:({"HIGH":0,"MEDIUM":1,"LOW":2}[r["stock"]],
                                 Decimal(r["maximum_rate"]),r["region"]))
    if not candidates:
        if any("error" in row for row in observed):
            raise PermissionError("GPU catalog or quote verification failed")
        raise NoAdmittedCapacity("no in-scope 96 GB GPU catalog quote in any region")
    account=pricing.account()
    for candidate in candidates:
        if fundable(account,Decimal(candidate["maximum_rate"]),lease_seconds=lease_seconds):return candidate
    raise PermissionError("no in-scope 96 GB GPU quote is fundable")


def wait_for_placement(x,deadline,*,select=None,clock=now,monotonic=time.monotonic,pause=time.sleep):
    """Retry only read-only stock absence, in the prepared controller, before any intent."""
    select=select or placement
    stop=monotonic()+CAPACITY_WAIT_SECONDS
    latest=deadline-timedelta(seconds=MIN_EXECUTION_SECONDS+ALLOCATION_MARGIN_SECONDS)
    while monotonic()<stop and clock()<latest:
        try:
            candidate=select(lease_seconds=x["lease_seconds"],approved_regions=x["approved_regions"])
        except NoAdmittedCapacity:
            print("CTDE_CAPACITY_WAIT=no_admitted_stock",flush=True)
            remaining=min(stop-monotonic(),(latest-clock()).total_seconds())
            if remaining<=0:break
            pause(min(CAPACITY_POLL_SECONDS,remaining))
            continue
        if clock()>=latest or monotonic()>=stop:
            raise TimeoutError("capacity arrived too late for safe execution")
        return candidate
    raise NoAdmittedCapacity("bounded capacity wait expired; no allocation")


def verify_prior_capacity_attempt():
    """Never use the newly qualified plan identity to evade the previous one-shot fence."""
    previous=mailbox(PRIOR_CAPACITY_ACTIVATION)
    if previous.allocation_intent(PRIOR_CAPACITY_PLAN) is not None:
        raise PermissionError("previous authorized plan consumed; reconcile before allocation")
    t=previous.read_message("terminal-request");w=previous.read_message("terminal-review")
    if not (t["activation"]==w["activation"]==PRIOR_CAPACITY_ACTIVATION
        and t["plan_ref"]==w["plan_ref"]==PRIOR_CAPACITY_PLAN
        and t["failure"]["stage"]=="region_selection"
        and t["known_pod_ids"]==w["known_pod_ids"]==[]
        and t["primary_cleanup_confirmed"] is True and w["independent_cleanup_confirmed"] is True
        and w["terminal_observed"] is True and t["receipt_ref"] is None):
        raise PermissionError("prior capacity-only failure not reconciled")


def validate_intent(intent,identity,plan,*,lease_seconds=LEASE_SECONDS,image=IMAGE,approved_region=None,approved_regions=None):
    if (not intent or intent.get("activation")!=identity.marker or intent.get("operation_id")!=identity.operation_id
        or intent.get("plan_ref")!=plan or intent.get("gpu_count")!=GPU_COUNT or intent.get("sku")!=GPU_SKU
        or intent.get("maximum_usd")!=str(MAX_COST) or intent.get("lease_seconds")!=lease_seconds
        or intent.get("disk_gb")!=DISK_GB or not valid_region(intent.get("region")) or not 0<Decimal(intent["maximum_rate"])<=MAX_RATE):
        raise PermissionError("watchdog intent scope differs")
    fence=region_fence(approved_region,approved_regions)
    if fence is not None and intent["region"] not in fence:raise PermissionError("watchdog region differs from approval")
    if intent.get("image",IMAGE)!=image:raise PermissionError("watchdog runtime image differs")
    if image!=IMAGE and (not dedicated_image(image) or not re.fullmatch(r"[a-f0-9]{64}",intent.get("setup_payload_sha256",""))):
        raise PermissionError("invalid baked image commitment")
    started=datetime.fromisoformat(intent["startup_started"]);end=datetime.fromisoformat(intent["startup_deadline"])
    if started.tzinfo is None or end.tzinfo is None or not 0<(end-started).total_seconds()<=STARTUP_SECONDS or end>datetime.fromisoformat(intent["deadline"]):
        raise PermissionError("startup fence exceeds approved window")
    return {"region":intent["region"],"sku":intent["sku"],"maximum_rate":Decimal(intent["maximum_rate"]),"image":image}

def startup_expired(intent,ready,*,identity,plan,image,known,at):
    """Watchdog admission depends on an exact successful setup receipt, never GPU heartbeat."""
    end=datetime.fromisoformat(intent["startup_deadline"])
    if ready is not None:
        verified=datetime.fromisoformat(ready["verified_at"])
        if (ready.get("activation")!=identity.marker or ready.get("plan_ref")!=plan
            or ready.get("pod_id") not in known or ready.get("image")!=image
            or ready.get("setup_payload_sha256")!=intent["setup_payload_sha256"]
            or not datetime.fromisoformat(intent["startup_started"])<=verified<end):
            raise PermissionError("startup receipt differs")
        return False
    return at>=end

def retain(box,artifacts,doc):
    raw=canonical_bytes(doc);ref=artifacts.put_bytes(raw,media_type="application/json").artifact_ref
    box.retain(ref,artifacts)
    return ref

def training_request(x,identity,selected,token,tls,entry,cmd,deadline,startup_deadline,intent,lock_hash,image):
    if selected["region"] not in region_fence(approved_regions=x["approved_regions"]):raise PermissionError("request region outside approved fence")
    worker=canonical_bytes(x["worker"])
    worker_hash=sha256(worker).hexdigest()
    body={"name":BASE_NAME,"gpu":{"id":GPU_SKU,"count":GPU_COUNT},"cloud":"SECURE","dataCenterIds":[selected["region"]],
          "image":image,"disk":DISK_GB,"mounts":GlobalVolumeConfig(GLOBAL).mounts(),"ports":["8787/tcp"],
          "entrypoint":entry,"cmd":cmd,"env":{**tls,"ANVIL_LIVE_ACTIVATION":identity.marker,
              "ANVIL_CTDE_QUALIFICATION":"sequential-runtime-v1","ANVIL_LIVE_TOKEN":token,
              "ANVIL_SEQUENTIAL_PLAN_B64":b64encode(worker).decode(),"ANVIL_SEQUENTIAL_PLAN_SHA256":worker_hash,
              "ANVIL_GPU_SKU":GPU_SKU,"ANVIL_DEADLINE_UTC":deadline.isoformat(),
              "ANVIL_SOURCE_SHA256":intent["source_sha256"],"ANVIL_PACKAGE_LOCK_SHA256":lock_hash,
              "ANVIL_SETUP_PAYLOAD_SHA256":intent["setup_payload_sha256"]}}
    if x["scope"]=="retained_exploratory_one_round_all_five":body["env"].update(ANVIL_PREBUILT_RUNTIME="1",ANVIL_SETUP_DEADLINE_UTC=startup_deadline.isoformat())
    return body

def validate_request_schema(body,identity,spec=None):
    """Check exact v2 shape before any durable allocation intent. Never transmit secrets."""
    from jsonschema import Draft202012Validator
    validate_create_mounts(body)
    fixture={**body,"name":identity.name,"env":{k:"fixture" for k in body["env"]}}
    fixture["env"].update(HEPHAESTUS_OPERATION_ID=identity.operation_id,HEPHAESTUS_REQUEST_SHA256="d"*64)
    if spec is None:
        with urlopen("https://api.runpod.io/v2/openapi.json",timeout=10) as stream:spec=json.load(stream)
    route=next(p for p in ("/v2/pods","/pods") if p in spec["paths"])
    schema=spec["paths"][route]["post"]["requestBody"]["content"]["application/json"]["schema"]
    errors=list(Draft202012Validator({"components":spec["components"],"allOf":[schema]}).iter_errors(fixture))
    if errors:raise ValueError("provider request schema rejected: "+str([(list(e.absolute_path),e.validator) for e in errors]))

def controller(x,identity,box,root):
    plan=digest(x);provider=provider_for("EU-CZ-1",root/"provider")
    artifacts=FileSystemArtifactStore(root/"objects")
    known=set();receipt_ref=None;failure=None;start=now();selected=None;stage="source_verification"
    observer=None;telemetry=None;review=None;compact_ref=None;setup_admitted=False;retained=x["scope"]=="retained_exploratory_one_round_all_five"
    try:
        require_source(x)
        stage="runtime_verification"
        lock_hash=sha256((ROOT/"requirements-anvil-live.lock").read_bytes()).hexdigest()
        image=x["runtime_image"] if retained else IMAGE
        if retained:
            image_receipt=load_image_receipt(x)
            from anvil_ctde_registry import verify_public_image
            registry=verify_public_image(image)
            if registry["amd64_manifest_digest"]!=x["runtime_amd64_digest"]:raise PermissionError("AMD64 image differs from qualified pull")
            print("CTDE_PUBLIC_RUNTIME_VERIFIED="+json.dumps(registry,sort_keys=True),flush=True)
            source_hash=image_receipt["runtime_manifest"]["source_sha256"]
            payload_hash=x["runtime_manifest_sha256"];payload=b"{}"
        else:
            overlay=Path(os.environ["CTDE_OVERLAY"]).read_bytes()
            if sha256(overlay).hexdigest()!=x["overlay_sha256"]:raise PermissionError("overlay artifact differs")
            source=source_archive();payload=make_prebuilt_payload(source,overlay)
            source_hash=sha256(source).hexdigest();payload_hash=sha256(payload).hexdigest()
        stage="watchdog_verification"
        audit.WATCHDOG_FILE=WATCHDOG
        hard=audit.active_watchdog(identity.marker,lease_seconds=x["lease_seconds"])
        deadline=hard-timedelta(seconds=CLEANUP_RESERVE_SECONDS+60)
        if now()+timedelta(minutes=90)>=deadline:raise PermissionError("insufficient qualification lease")
        stage="allocation_fence"
        no_previous_pod(provider)
        verify_startup_predecessor(x)
        verify_prior_capacity_attempt()
        verify_role_failure_predecessor()
        if box.allocation_intent(plan) is not None or identity.discover(provider):
            raise PermissionError("one-use allocation already consumed")
        # Complete TLS and live OpenAPI retrieval before the stock polling window.
        stage="prepare_request"
        token=token_hex(32);print("::add-mask::"+token,flush=True)
        certificate,tls=new_session_tls(deadline);print("::add-mask::"+tls["ANVIL_TLS_KEY_B64"],flush=True)
        if retained:entry,cmd=["python","-u"],["/opt/anvil-runtime/source/scripts/anvil_live_pod_gateway.py"]
        else:entry,cmd=gateway_launch((ROOT/"scripts/anvil_live_pod_gateway.py").read_bytes())
        with urlopen("https://api.runpod.io/v2/openapi.json",timeout=10) as stream:request_spec=json.load(stream)
        # One process, already supervised. No downstream CI runner start between quote and create.
        stage="region_selection"
        selected=wait_for_placement(x,deadline)
        provider=provider_for(selected["region"],root/"provider")
        if now()+timedelta(seconds=MIN_EXECUTION_SECONDS+ALLOCATION_MARGIN_SECONDS)>=deadline:
            raise PermissionError("insufficient lease after quote")
        print("CTDE_SELECTED_PLACEMENT="+json.dumps(selected,sort_keys=True),flush=True)
        startup_started=now();startup_deadline=min(deadline,startup_started+timedelta(seconds=STARTUP_SECONDS))
        intent={"schema":"anvil.first-live-allocation-intent.v1","plan_ref":plan,"activation":identity.marker,
                "operation_id":identity.operation_id,"gpu_count":GPU_COUNT,"sku":GPU_SKU,"region":selected["region"],
                "maximum_rate":selected["maximum_rate"],"maximum_usd":str(MAX_COST),
                "lease_seconds":x["lease_seconds"],"disk_gb":DISK_GB,"deadline":deadline.isoformat(),
                "source_sha256":source_hash,"setup_payload_sha256":payload_hash,"image":image,
                "startup_started":startup_started.isoformat(),"startup_deadline":startup_deadline.isoformat()}
        body=training_request(x,identity,selected,token,tls,entry,cmd,deadline,startup_deadline,intent,lock_hash,image)
        stage="validate_request_schema"
        validate_request_schema(body,identity,spec=request_spec)
        if now()>=startup_deadline or now()+timedelta(seconds=MIN_EXECUTION_SECONDS)>=deadline:
            raise TimeoutError("insufficient execution window before intent")
        stage="consume_intent"
        box.consume_allocation(plan,intent)
        # Never retry this call, even on an HTTP/provider acknowledgement failure.
        stage="provider_create"
        if now()>=startup_deadline or now()+timedelta(seconds=MIN_EXECUTION_SECONDS)>=deadline:
            raise TimeoutError("insufficient execution window before allocation")
        pod=provider._create_pod(body,operation_id=identity.marker,gpu_type_ids=[GPU_SKU])
        pod_id=pod["id"]
        if not re.fullmatch(r"[A-Za-z0-9]{4,40}",pod_id):raise PermissionError("invalid created Pod ID")
        known.add(pod_id);print("CTDE_EXACT_POD="+pod_id,flush=True)
        def check():
            observed=provider.get_pod(pod_id)
            if not identity.qualified(observed,**validate_intent(intent,identity,plan,lease_seconds=x["lease_seconds"],image=image,approved_regions=x["approved_regions"])):raise PermissionError("provider resource differs")
            return observed
        stage="provider_identity_readback"
        check()
        box.publish_message("runtime",{"pod_id":pod_id,"activation":identity.marker,"plan_ref":plan})
        client=DirectAnvilGatewayClient(pod_id,token,startup_deadline,certificate,check)
        stage="gateway_health"
        health_deadline=startup_deadline
        previous=None
        while now()<health_deadline:
            h=health_probe(client)
            if h!=previous:print("CTDE_HEALTH="+json.dumps(h),flush=True);previous=h
            if h["reason"]=="ready":break
            time.sleep(3)
        else:raise TimeoutError("GPU gateway health unavailable")
        stage="live_telemetry_admission"
        telemetry_client=DirectAnvilGatewayClient(pod_id,token,deadline,certificate,check)
        telemetry_client.base=client.base
        observer=LiveObserver(telemetry_client,box,Path(os.environ["CTDE_RESULT_DIR"]),pod=pod_id,activation=identity.marker,plan_ref=plan)
        observer.start()
        stage="gateway_setup"
        setup=client.execute_setup(payload,deadline=startup_deadline)
        if setup!={"source_sha256":intent["source_sha256"],"lock_sha256":lock_hash,"setup_payload_sha256":intent["setup_payload_sha256"]}:
            raise PermissionError("worker setup differs")
        if now()>=startup_deadline:raise TimeoutError("startup admission arrived too late")
        box.publish_message("setup-ready",{"activation":identity.marker,"plan_ref":plan,"pod_id":pod_id,
            "setup_payload_sha256":payload_hash,"image":image,"verified_at":now().isoformat()})
        setup_admitted=True;client.deadline=deadline
        print("CTDE_WORKER_SETUP_VERIFIED=true",flush=True)
        stage="real_cooperative_round"
        result=client.execute("qualify",b"{}")
        if result.get("pod_id")!=pod_id:raise PermissionError("worker result Pod identity differs")
        receipt_ref=retain(box,artifacts,result)
        print("CTDE_REAL_GPU_RECEIPT_REF="+receipt_ref,flush=True)
        print("CTDE_REAL_GPU_RESULT="+json.dumps(result,sort_keys=True),flush=True)
        from hephaestus.schemas.anvil_ctde import ROLES
        expected_plan=dict(x["worker"],pod_id=pod_id,deadline=deadline.isoformat())
        if (result.get("schema")!="anvil.ctde-sequential-real-result.v1"
                or result.get("plan_ref")!=digest(expected_plan)
                or result.get("rounds")!=1 or set(result.get("roles",{}))!=set(ROLES)
                or any(r.get("cold_reload_verified") is not True or r.get("changed_parameters",0)<=0 for r in result["roles"].values())
                or result.get("disposable") is not (not retained) or result.get("weights_retained") is not retained
                or result.get("optimizer_retained") is not retained):
            raise RuntimeError("real population qualification incomplete")
        evidence=result["evidence"]
        if (digest(evidence["document"])!=evidence["sha256"] or len(canonical_bytes(evidence["document"]))!=evidence["bytes"]
                or evidence["bytes"]>1500000
                or evidence["document"].get("opportunity_protocol_ref")!=OPPORTUNITY_REF):raise PermissionError("compact receipt differs or opportunity protocol absent")
        if retained:
            validate_export_receipt(result["export"],frontier_ref=evidence["document"]["frontier_ref"],activation=identity.marker,maximum_bytes=RETAINED["maximum_export_bytes"])
        elif result.get("export") is not None:raise PermissionError("unexpected population export")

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
        # Bounded human inspection, only after exact Pod admission. The watchdog
        # remains active; never extend the original authorized lease.
        try:
            if retained and setup_admitted and observer and observer.started:
                check()
                try:
                    compact=client.request("/sequential-evidence")
                    if (digest(compact["document"])!=compact["sha256"]
                        or len(canonical_bytes(compact["document"]))!=compact["bytes"]
                        or compact["bytes"]>RETAINED["maximum_evidence_bytes"]):
                        raise PermissionError("compact readback differs")
                    compact_ref=retain(box,artifacts,compact)
                    out=Path(os.environ["CTDE_RESULT_DIR"]);out.mkdir(parents=True,exist_ok=True)
                    (out/"compact-evidence.json").write_bytes(canonical_bytes(compact))
                    print("CTDE_COMPACT_EVIDENCE_REF="+compact_ref,flush=True)
                except Exception as exc:print("CTDE_COMPACT_EVIDENCE_READBACK_ERROR="+type(exc).__name__,flush=True)
                review_end=min(deadline,now()+timedelta(seconds=0 if failure is not None else RETAINED["review_seconds"]))
                review={"pod_id":pod_id,"until":review_end.isoformat(),"receipt_ref":receipt_ref,"failed":failure is not None}
                print("CTDE_OPERATOR_REVIEW="+json.dumps(review,sort_keys=True),flush=True)
                while now()<review_end:time.sleep(min(2,max(0,(review_end-now()).total_seconds())))
        except Exception as exc:print("CTDE_OPERATOR_REVIEW_ERROR="+type(exc).__name__,flush=True)
        if observer:
            try:observer.stop_collection()
            except Exception as exc:print("CTDE_TELEMETRY_STOP_ERROR="+type(exc).__name__,flush=True)
        cleanup=identity.cleanup(provider,known_ids=known)
        if observer:
            try:telemetry=observer.finish()
            except Exception as exc:telemetry={"complete_through_final_drain":False,"error_type":type(exc).__name__}
        terminal={"plan_ref":plan,"activation":identity.marker,"known_pod_ids":sorted(known),
                  "receipt_ref":receipt_ref,"primary_cleanup_confirmed":cleanup,"failure":failure,
                  "selected":selected,"elapsed_seconds":(now()-start).total_seconds(),"telemetry":telemetry,"operator_review":review,"compact_evidence_ref":compact_ref,"scientific_claim":False}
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
        verify_startup_predecessor(x)
        verify_prior_capacity_attempt()
        verify_role_failure_predecessor()
        if identity.discover(provider) or box.allocation_intent(plan) is not None:
            raise PermissionError("already allocated or consumed")
        print("CTDE_WATCHDOG_READY=true",flush=True)
        return
    jobs=audit.read_json(audit.GITHUB+"/actions/runs/"+os.environ["GITHUB_RUN_ID"]+"/jobs",os.environ["GITHUB_TOKEN"])["jobs"]
    jobs=[j for j in jobs if j["name"]=="watchdog" and j["status"]=="in_progress"]
    if len(jobs)!=1:raise PermissionError("watchdog job not uniquely active")
    started=datetime.fromisoformat(jobs[0]["started_at"].replace("Z","+00:00"))
    deadline=started+timedelta(seconds=x["lease_seconds"])
    known=set();terminal=None;errors=0
    image=x.get("runtime_image",IMAGE);startup_abort=False
    try:
        while (deadline-now()).total_seconds()>CLEANUP_RESERVE_SECONDS:
            try:
                rows=identity._known_live(provider,known)
                errors=0
            except (RunPodApiError,URLError,TimeoutError,OSError):
                errors+=1
                if errors>=3:raise RuntimeError("provider readback lost")
                time.sleep(5);continue
            intent=box.allocation_intent(plan)
            if rows:
                scope=validate_intent(intent,identity,plan,lease_seconds=x["lease_seconds"],image=image,approved_regions=x["approved_regions"])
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
            if intent is not None:
                validate_intent(intent,identity,plan,lease_seconds=x["lease_seconds"],image=image,approved_regions=x["approved_regions"])
                try:ready=box.read_message("setup-ready")
                except FileNotFoundError:ready=None
                if startup_expired(intent,ready,identity=identity,plan=plan,image=image,known=known,at=now()):
                    if not startup_abort:print("CTDE_WATCHDOG_STARTUP_TIMEOUT=true",flush=True)
                    startup_abort=True
                    # Terminate immediately; continue watching for late create acknowledgements.
                    if rows and not identity.cleanup(provider,known_ids=known):
                        print("CTDE_WATCHDOG_STARTUP_CLEANUP_UNCONFIRMED=true",flush=True)
            if known and not rows and terminal is None:
                # The controller may still be writing its final receipt; keep
                # supervision until terminal or the hard cleanup reserve.
                pass
            time.sleep(5)
    finally:
        cleanup=identity.cleanup(provider,known_ids=known)
        report={"schema":"anvil.ctde-runtime-review.v1","activation":identity.marker,"plan_ref":plan,
                "known_pod_ids":sorted(known),"independent_cleanup_confirmed":cleanup,
                "terminal_observed":terminal is not None,"startup_timeout":startup_abort,"scientific_claim":False}
        if terminal and terminal.get("receipt_ref"):
            doc=read_verified_json(box,terminal["receipt_ref"])
            if doc.get("pod_id") not in known:raise PermissionError("retained receipt Pod differs")
            report.update(receipt_ref=terminal["receipt_ref"],receipt_hash_verified=True)
        box.publish_message("terminal-review",report)
        print("CTDE_WATCHDOG_TERMINAL="+json.dumps(report,sort_keys=True),flush=True)

def main():
    x=load_launch();marker=os.environ["GITHUB_SHA"];identity=SequentialPodIdentity(marker)
    box=mailbox(marker)
    mode=sys.argv[1]
    with TemporaryDirectory(prefix="ctde-runtime-"+mode+"-") as root:
        if mode=="controller":controller(x,identity,box,Path(root))
        elif mode in ("prime","watch"):watchdog(x,identity,box,Path(root),mode)
        else:raise ValueError("unknown qualification operation")
if __name__=="__main__":main()
