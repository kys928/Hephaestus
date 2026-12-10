"""Inactive V5 FP32 joint-backward controller with bounded provider rejection diagnostics. Exact image pins; fresh authorization required."""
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
from hephaestus.providers.runpod.anvil_judge_diagnostic import IDENTITY,JUDGE_ADAPTER_SHA256,verify_envelope as verify_v2_envelope
from hephaestus.llm.anvil_judge_fp32_receipts import PHASES,PREFIX,collect_fp32,PROFILE_REF
from hephaestus.providers.runpod.anvil_watchdog_fence import WatchdogFence,watch_until_closed,optional
from hephaestus.storage.verified import canonical_bytes
from hephaestus.providers.runpod.anvil_ctde_sequential_lease import SequentialPodIdentity, GPU_SKU, DISK_GB, DISK_ALLOWANCE, MAX_RATE
from hephaestus.providers.runpod.anvil_live_lease import GLOBAL
from hephaestus.providers.runpod.global_volume import GlobalVolumeConfig
from hephaestus.providers.runpod.anvil_live_startup import health_probe
from hephaestus.providers.runpod.anvil_live_transport import DirectAnvilGatewayClient, new_session_tls, WorkerOperationFailure
from hephaestus.providers.runpod.execution import RunPodApiError, validate_create_mounts
from hephaestus.providers.runpod.cost_intelligence import ReadOnlyRunPodPricing

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
import anvil_ctde_sequential_control as campaign
IMAGE="ghcr.io/kys928/hephaestus-anvil-runtime@sha256:66e11b17679e67cef0e539a458e7a4744696d83dde941c196a2e4081bdcd4982"
CHILD="sha256:702f13e4198bd0f41fcec76091360deb4b380fc62e2edbbc008fcb7309b17021"
MANIFEST="371be047bb03f224fc4a8d7c159822b1ee20d17ff5aa28e03304733412d61714"
SOURCE="e7124c4c8e18852a9a4b569098347fe7565cbcaf43cb1e61faa279e45c9d7413"
IMAGE_SOURCE="76c9796d32a3bf59c0ebda929b5d8179582f803c"
IMAGE_RUN=48669831342
IMAGE_BRANCH="repair/anvil-runpod-rejection-diagnostics-20261210"
BRANCH="repair/anvil-judge-fp32-v5-admission-20261211"
LOCK="01dd1ff5af4241ac9b6f97f02009dcf21f30836fb3fa1687576eeece96d93c92"
WORKER=(HERE/"anvil-ctde-judge-fp32-worker.py").read_bytes()
WORKFLOW="anvil-ctde-judge-fp32-v5-gpu.yml"
BASE="hephaestus-anvil-ctde-judge-fp32-v5"
REGIONS=("EU-CZ-1","EUR-IS-1","EUR-IS-2")
LEASE=900; STARTUP=300; CLEANUP=90; MAX_COST=Decimal("0.70")
FAILURE_ACTIVATION="648e241f6341f39bb1549ad95dcb9be81c7bb7ba"
FAILURE_PLAN="sha256:388bb95424e1e951309ea1ea99193ffc0ea92331479fd17c2e5905931c2a96f4"
FAILURE_POD="yh0earpmaol0fz"
FAILURE_PATH="docs/evidence/anvil-ctde-judge-likelihood-20261210/frozen-result.json"
PRIOR_PROBE_ACTIVATION="ba1b98e0dd872afee6aedadd5bf0e1401cf7b3c4"
PRIOR_PROBE_PLAN="sha256:c85b4e6aa08043634883022aed2ebd1e43e9dc8cfce66c46828c50cc02fbbd4c"
PRIOR_PROBE_POD="oc843qnono4c98"
PRIOR_PROBE_PATH="docs/evidence/anvil-ctde-judge-probe-cache-20261210/frozen-result.json"
APPROVAL=ROOT/"configs/research/anvil_ctde_judge_fp32_v5_launch.json"
SCOPE={"schema":"anvil.judge-fp32.scope.v1","campaign":"20261211-judge-fp32-joint-02",
    "image":IMAGE,"amd64":CHILD,"runtime_manifest":MANIFEST,"worker_sha256":sha256(WORKER).hexdigest(),
    "regions":list(REGIONS),"sku":GPU_SKU,"gpu_count":1,"disk_gb":DISK_GB,"global_volume":GLOBAL,
    "maximum_rate_usd":str(MAX_RATE),"maximum_usd":str(MAX_COST),"lease_seconds":LEASE,
    "startup_seconds":STARTUP,"maximum_pods":1,"role":"judge","optimizer_steps":0,
    "gradient_probe":True,"persistent_export":False,"protected_evaluation":False,
    "image_source":IMAGE_SOURCE,"image_run_id":IMAGE_RUN,"profile_ref":PROFILE_REF,"natural_sample_count":6,"natural_token_cap":384,"minimum_long_sample":64,"teacher_rows":4,"production_qualification":False}
PLAN=digest(SCOPE)
def now():return datetime.now(timezone.utc)
class Identity(SequentialPodIdentity):
    @property
    def name(self):return BASE+"-"+self.operation_id[:32]

def funded(account,rate):
    hours=Decimal(LEASE)/3600
    return (not account.autopay_enabled and 0<rate<=MAX_RATE and rate*hours<=MAX_COST
        and account.credit_balance_usd>=(rate+account.already_spending_usd_per_hour)*hours+Decimal(".05"))

def request_body(marker,token,tls,deadline,region,startup_deadline=None):
    if region not in REGIONS:raise PermissionError("region outside probe scope")
    startup_deadline=startup_deadline or deadline
    # Fixed executable bytes, not a remote shell or an operator-provided command.
    payload=b64encode(WORKER).decode()
    code=("import base64,runpy;from pathlib import Path;"
          "p=Path('/tmp/anvil-judge-replay-worker.py');"
          f"p.write_bytes(base64.b64decode({payload!r}));runpy.run_path(str(p),run_name='__main__')")
    return {"name":BASE,"gpu":{"id":GPU_SKU,"count":1},"cloud":"SECURE","dataCenterIds":[region],
        "image":IMAGE,"disk":DISK_GB,"mounts":GlobalVolumeConfig(GLOBAL).mounts(),"ports":["8787/tcp"],
        "entrypoint":["python","-u","-c"],"cmd":[code],
        "env":{**tls,"ANVIL_LIVE_ACTIVATION":marker,"ANVIL_CTDE_QUALIFICATION":"sequential-runtime-v1",
            "ANVIL_LIVE_TOKEN":token,"ANVIL_PREBUILT_RUNTIME":"1","ANVIL_GPU_SKU":GPU_SKU,
            "ANVIL_DEADLINE_UTC":deadline.isoformat(),"ANVIL_SETUP_DEADLINE_UTC":startup_deadline.isoformat(),
            "ANVIL_SOURCE_SHA256":SOURCE,"ANVIL_PACKAGE_LOCK_SHA256":LOCK,"ANVIL_SETUP_PAYLOAD_SHA256":MANIFEST}}

def verify_schema(body):
    from jsonschema import Draft202012Validator
    with urlopen("https://api.runpod.io/v2/openapi.json",timeout=10) as stream: spec=json.load(stream)
    route=next(p for p in ("/v2/pods","/pods") if p in spec["paths"])
    schema=spec["paths"][route]["post"]["requestBody"]["content"]["application/json"]["schema"]
    errors=list(Draft202012Validator({"components":spec["components"],"allOf":[schema]}).iter_errors(body))
    if errors: raise ValueError("provider request schema rejected: "+str([(list(e.absolute_path),e.validator) for e in errors]))

V3_ACTIVATION="bdd830648d17344db079805367152fabdfba3b8c"
V3_PLAN="sha256:38bfea2172f4f1f70b0fdc8aca1ab24223e938fd40e38fdb264569e00214d93f"
V3_POD="sd6h43bs3yuvya"
V3_RECEIPT="sha256:685017f0d38a1416603c5d0b67d1b9f6ba2c990673c5e1a78acd404c1df9a4a8"
V3_PATH="docs/evidence/anvil-ctde-judge-v3-numerics-20261210/frozen-result.json"

V4_ACTIVATION="e3cf137ada3bb4eae672659a6c8eaae08713c68c"
V4_PLAN="sha256:d5915160927fb40e1f0635094c59ad80c656ee37c233430fa6f55cb59b7b0b66"
V4_PATH="docs/evidence/anvil-ctde-judge-v4-joint-20261210/frozen-result.json"

def verify_v4_records(frozen,box):
    t=frozen["controller"];w=frozen["watchdog"]
    if (frozen["run_id"]!=48664255586 or frozen["controller_job_id"]!=149573029602
            or frozen["watchdog_job_id"]!=149573029095 or frozen["controller_job_conclusion"]!="failure"
            or frozen["watchdog_job_conclusion"]!="failure" or t["activation"]!=V4_ACTIVATION
            or w["activation"]!=V4_ACTIVATION or t["plan_ref"]!=V4_PLAN or w["plan_ref"]!=V4_PLAN
            or digest(t["scope"])!=V4_PLAN or V4_PLAN==PLAN or t["known"]!=[] or w["known"]!=[]
            or t["create_state"]!="attempted" or t["cleanup"] is not True
            or t["failure"]!={"stage":"create","type":"AmbiguousRunPodOperation","http_status":400}
            or t["result"] is not None or t["baked_setup_verified"] is not False
            or w["cleanup"] is not False or w["closed"] is not False or w["observed_live"] is not False):
        raise PermissionError("V4 failure identity differs")
    intent=box.allocation_intent(V4_PLAN)
    if not intent or intent["activation"]!=V4_ACTIVATION or intent["plan_ref"]!=V4_PLAN or intent["placement"]!=t["scope"]:
        raise PermissionError("V4 consumed intent differs")
    if box.read_message("terminal-request")!=t or box.read_message("terminal-review")!=w:
        raise PermissionError("V4 terminal records differ")
    request=box.read_message("watchdog-create-request");grant=box.read_message("watchdog-create-grant")
    if (request["activation"]!=V4_ACTIVATION or grant["activation"]!=V4_ACTIVATION
            or request["plan_ref"]!=V4_PLAN or grant["plan_ref"]!=V4_PLAN
            or grant["request_ref"]!=digest(request)
            or any(request[k]!=intent[k] for k in ("region","rate","deadline"))):
        raise PermissionError("V4 grant differs")

def predecessor(provider):
    historical=runpy.run_path(str(HERE/"anvil-ctde-judge-fp32.py"))
    historical["predecessor"](provider)
    frozen=json.loads((ROOT/V4_PATH).read_bytes())
    verify_v4_records(frozen,mailbox(V4_ACTIVATION))
    token=os.environ["GITHUB_TOKEN"]
    jobs=audit.read_json(audit.GITHUB+"/actions/runs/48667076436/jobs",token)["jobs"]
    if {(j["id"],j["name"],j["conclusion"]) for j in jobs}!={(149582949984,"audit","success")}:
        raise PermissionError("V4 independent post-run custody audit differs")
    if historical["Identity"](V4_ACTIVATION).discover(provider):
        raise PermissionError("V4 resource remains")
    no_previous_pod(provider)

def expected_roster():
    from hephaestus.research.anvil_scenarios import generate
    from hephaestus.research.anvil_role_opportunity import prepare_opportunity
    from hephaestus.training.anvil_ctde import slot_seed
    specs=[s for s in generate() if s.split=="train"]
    if digest([s.identity for s in specs])!="sha256:a1686f8f4a679dac2c659270a2f1c1d0d3501b92e1788b453516af2a51fcc718":
        raise PermissionError("train corpus differs")
    rows=[]
    for spec in sorted(specs,key=lambda s:s.identity)[:2]:
        ep,prefix=prepare_opportunity(spec,"judge")
        for seed in (271828,314159,161803):
            rows.append((spec.identity,prefix["prefix_state_ref"],slot_seed(seed,"judge",ep.visits["judge"])))
    return rows

def verify_fp32(envelope,pod_id):
    keys={"schema","status","phase_receipts","result"}
    if not isinstance(envelope,dict) or envelope.get("schema")!="anvil.judge-fp32-envelope.v1":raise ValueError("envelope")
    status=envelope.get("status")
    if status not in ("completed","timeout","worker_failed") or set(envelope)!=(keys|({"failure"} if status=="worker_failed" else set())):
        raise ValueError("envelope shape")
    r=envelope["phase_receipts"]
    if not isinstance(r,list) or len(r)>2*len(PHASES):raise ValueError("phase list")
    rows=collect_fp32("\n".join(PREFIX+json.dumps(x,allow_nan=False) for x in r))
    if len(rows)!=len(r) or any(x["memory"]["total_bytes"]<90*1024**3 for x in rows):raise ValueError("phase identity")
    completed={x["phase"]:x["data"] for x in rows if x["status"]=="completed"}
    samples=completed.get("rollout",{}).get("samples",[])
    if samples and [(s["scenario_ref"],s["prefix_ref"],s["seed"]) for s in samples]!=expected_roster():
        raise PermissionError("frozen trajectory roster differs")
    joint=completed.get("joint_backward")
    if joint is not None and [x["tokens"] for x in joint["likelihoods"]]!=[s["tokens"] for s in samples[:len(joint["likelihoods"])]]:
        raise ValueError("likelihood sample lengths differ")
    longest=max((x["tokens"] for x in samples),default=0)
    out={"schema":envelope["schema"],"status":status,"phase_receipts":rows,"result":None,
         "joint_backward_passed":False,"long_trajectory_covered":False,"production_qualified":False}
    result=envelope["result"]
    if status!="completed":
        if result is not None:raise ValueError("partial result")
        if status=="worker_failed":
            if not isinstance(envelope["failure"],dict):raise ValueError("worker failure")
            out["failure"]=WorkerOperationFailure("qualify",{"detail":envelope["failure"]}).diagnostic
        return out
    if len(rows)!=2*len(PHASES) or joint is None:raise ValueError("missing completed phases")
    expected={k:v for k,v in IDENTITY.items() if k not in ("schema","alternate")}
    expected.update(schema="anvil.judge-fp32-probe.v1",pod_id=pod_id,adapter_sha256=JUDGE_ADAPTER_SHA256,
                    policy_ref="sha256:eb0c36601410ffa171f0dacd6c5b3e9ef28a2fff907b8d07e91526100a2f9f6a",
                    parameter_count=3836021760,profile_ref=PROFILE_REF,longest_natural_tokens=longest,
                    long_trajectory_covered=longest>=64,joint_backward_passed=joint["qualified"],production_qualified=False)
    if not isinstance(result,dict) or set(result)!=set(expected)|{"vram_bytes"} or any(type(result[k]) is not type(v) or result[k]!=v for k,v in expected.items()):
        raise PermissionError("exact certified result differs")
    if type(result["vram_bytes"]) is not int or result["vram_bytes"]<90*1024**3 or abs(result["vram_bytes"]-rows[0]["memory"]["total_bytes"])>1024**3:
        raise ValueError("VRAM differs")
    out.update(result=result,joint_backward_passed=joint["qualified"],long_trajectory_covered=longest>=64)
    return out

def execute_and_retain(client,box,*,activation,plan_ref,pod_id):
    intent=box.allocation_intent(plan_ref)
    if not intent or intent["activation"]!=activation or intent["plan_ref"]!=plan_ref or digest(intent["placement"])!=plan_ref:
        raise PermissionError("allocation intent differs")
    evidence=verify_fp32(client.execute("qualify",b"{}"),pod_id)
    receipt={"schema":"anvil.judge-fp32-controller-receipt.v1","activation":activation,
             "plan_ref":plan_ref,"pod_id":pod_id,"evidence":evidence}
    box.publish_message("telemetry-000000",receipt)
    if box.read_message("telemetry-000000")!=receipt:raise PermissionError("receipt readback differs")
    return receipt

def live_job(marker):
    """Non-waiting check, repeated immediately before the single create POST."""
    token=os.environ["GITHUB_TOKEN"];run_id=os.environ["GITHUB_RUN_ID"]
    r=audit.read_json(audit.GITHUB+"/actions/runs/"+run_id,token)
    if r["head_sha"]!=marker or r["run_attempt"]!=1 or r["status"]!="in_progress":
        raise PermissionError("exact watchdog run is not active")
    jobs=audit.read_json(audit.GITHUB+"/actions/runs/"+run_id+"/jobs",token)["jobs"]
    hits=[j for j in jobs if j["name"]=="watchdog" and j["status"]=="in_progress"]
    if len(hits)!=1:raise PermissionError("watchdog job exited")
    steps={x["name"]:x for x in hits[0]["steps"]}
    if steps.get("Prime exact audit watchdog",{}).get("conclusion")!="success" or steps.get("Watch for exact audit Pod",{}).get("status")!="in_progress":
        raise PermissionError("watchdog step not active")
    return datetime.fromisoformat(hits[0]["started_at"].replace("Z","+00:00"))

class FencedGateway(DirectAnvilGatewayClient):
    def __init__(self,*args,fence,**kwargs):
        super().__init__(*args,**kwargs);self.fence=fence
    def request(self,path,raw=None):
        # PermissionError is an OSError subclass and the underlying transport
        # deliberately retries transient OSErrors. Convert a failed lease to a
        # fatal runtime error, so no additional operation is sent.
        try:self.fence.assert_live()
        except Exception as exc:raise RuntimeError("independent watchdog liveness unverified") from exc
        return super().request(path,raw)

def independent_review(box,fence,known,state,hard):
    while now()<hard:
        row=optional(box,"terminal-review")
        if row is not None:
            if row["activation"]!=fence.activation or row["plan_ref"]!=fence.plan or row["cleanup"] is not True or row["closed"] is not True or row["fault"] is not None or not set(known).issubset(row["known"]):
                raise PermissionError("independent final teardown unverified")
            if state=="acknowledged" and (set(row["known"])!=set(known) or row["observed_live"] is not True):
                raise PermissionError("watchdog did not supervise acknowledged Pod")
            return row
        time.sleep(2)
    raise TimeoutError("independent teardown receipt unavailable")

def require_image_source():
    if IMAGE_RUN<=0 or not re.fullmatch(r"ghcr.io/kys928/hephaestus-anvil-runtime@sha256:[a-f0-9]{64}",IMAGE) or not re.fullmatch(r"sha256:[a-f0-9]{64}",CHILD) or not all(re.fullmatch(r"[a-f0-9]{64}",x) for x in (MANIFEST,SOURCE)):
        raise PermissionError("V5 image qualification not pinned")
    import subprocess
    subprocess.run(["git","diff","--quiet",IMAGE_SOURCE,"HEAD","--",*campaign.SOURCE_PATHS],cwd=ROOT,check=True)
    subprocess.run(["git","diff","--quiet",IMAGE_SOURCE,"HEAD","--","docs/operations/anvil-ctde-judge-fp32-worker.py"],cwd=ROOT,check=True)
    token=os.environ["GITHUB_TOKEN"]
    run=audit.read_json(audit.GITHUB+"/actions/runs/"+str(IMAGE_RUN),token)
    if not (run["conclusion"]=="success" and run["head_sha"]==IMAGE_SOURCE and run["head_branch"]==IMAGE_BRANCH
            and run["event"]=="push" and run["path"]==campaign.QUALIFICATION_WORKFLOW):
        raise PermissionError("exact image build/pull run not qualified")
    jobs=audit.read_json(audit.GITHUB+"/actions/runs/"+str(IMAGE_RUN)+"/jobs",token)["jobs"]
    required={"integrity-and-activation-boundaries","original-r10-full-cpu-regression",
              "anvil-runpod-rejection-cpu","anvil-runpod-rejection-image-build","anvil-runpod-rejection-image-pull"}
    if {j["name"] for j in jobs if j["conclusion"]=="success"}!=required:
        raise PermissionError("complete image qualification absent")
    expected={149596701669:"anvil-runpod-rejection-image-build",149598628184:"anvil-runpod-rejection-image-pull"}
    if {j["id"]:j["name"] for j in jobs if j["id"] in expected and j["conclusion"]=="success"}!=expected:
        raise PermissionError("image build or independent pull job differs")

def require_source():
    import subprocess
    x=json.loads(APPROVAL.read_bytes())
    if set(x)!={"scope","authorized","qualified_source","cpu_run_id"} or x["scope"]!=SCOPE or x["authorized"] is not True:
        raise PermissionError("fresh exact V5 probe approval absent")
    require_image_source()
    token=os.environ["GITHUB_TOKEN"]
    if not re.fullmatch(r"[a-f0-9]{40}",x["qualified_source"]) or type(x["cpu_run_id"]) is not int:
        raise PermissionError("invalid qualification")
    run=audit.read_json(audit.GITHUB+"/actions/runs/"+str(x["cpu_run_id"]),token)
    if not (run["conclusion"]=="success" and run["head_sha"]==x["qualified_source"] and run["event"]=="push"
            and run["head_branch"]==BRANCH and run["path"]==campaign.QUALIFICATION_WORKFLOW):
        raise PermissionError("exact qualified V5 source absent")
    jobs=audit.read_json(audit.GITHUB+"/actions/runs/"+str(x["cpu_run_id"])+"/jobs",token)["jobs"]
    required={"original-r10-full-cpu-regression","integrity-and-activation-boundaries","anvil-judge-fp32-v5-admission"}
    if {j["name"] for j in jobs if j["conclusion"]=="success"}!=required:
        raise PermissionError("complete V5 CPU admission absent")
    changed=subprocess.check_output(["git","diff","--name-only",x["qualified_source"],"HEAD"],cwd=ROOT,text=True).splitlines()
    if set(changed)!={str(APPROVAL.relative_to(ROOT)),".github/workflows/"+WORKFLOW}:
        raise PermissionError("activation differs beyond exact two files")
    if (ROOT/".github/workflows"/WORKFLOW).read_bytes()!=(HERE/WORKFLOW).read_bytes():
        raise PermissionError("active V5 workflow differs from qualified template")
    if subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()!=os.environ["GITHUB_SHA"]:
        raise PermissionError("activation checkout differs")

def preflight(provider,deadline):
    predecessor(provider)
    registry=verify_public_image(IMAGE)
    if registry["amd64_manifest_digest"]!=CHILD:raise PermissionError("registry child differs")
    price=ReadOnlyRunPodPricing(bearer_token=os.environ["RUNPOD_API_KEY"])
    if price._request("https://api.runpod.io/v2/global-volumes/"+GLOBAL,"GET",None).get("id")!=GLOBAL:
        raise PermissionError("Global Volume identity differs")
    until=min(deadline-timedelta(seconds=480),now()+timedelta(seconds=90))
    while now()<until:
        candidates=[]
        for region in REGIONS:
            row=price._request("https://api.runpod.io/v2/catalog/datacenters/"+region+"?include=GPU_AVAILABILITY","GET",None)
            if row["id"]!=region:raise PermissionError("catalog identity differs")
            hits=[r for r in row.get("gpuAvailability",[]) if r.get("id")==GPU_SKU and r.get("availability") in ("LOW","MEDIUM","HIGH")]
            if len(hits)!=1:continue
            q=price.quote_gpu(gpu_id=GPU_SKU,datacenter_id=region,cloud="SECURE")
            rate=q.price_usd_per_hour+DISK_ALLOWANCE
            if q.gpu_memory_gb!=96 or not 0<rate<=MAX_RATE:raise PermissionError("probe quote outside scope")
            candidates.append((rate,region))
        if candidates:
            account=price.account()
            rate,region=min(candidates)
            if not funded(account,rate):raise PermissionError("probe funding failed")
            print("JUDGE_PROBE_PREFLIGHT="+json.dumps({"region":region,"rate":str(rate),"balance":str(account.credit_balance_usd),"scope":SCOPE}),flush=True)
            return region,rate
        time.sleep(3)
    raise RuntimeError("no admitted probe stock within bounded window")

def check(identity,pod,region,rate):
    if region not in REGIONS or not identity.qualified(pod,region=region,sku=GPU_SKU,maximum_rate=rate,image=IMAGE):
        raise PermissionError("exact Judge probe placement differs")
    return pod

def main(mode):
    for k,v in {"GITHUB_REPOSITORY":"kys928/Hephaestus","GITHUB_REF":"refs/heads/"+BRANCH,
        "GITHUB_ACTOR":"kys928","GITHUB_EVENT_NAME":"push","GITHUB_RUN_ATTEMPT":"1"}.items():
        if os.environ.get(k)!=v:raise PermissionError("fresh one-use activation required")
    require_source()
    marker=os.environ["GITHUB_SHA"]; identity=Identity(marker); box=mailbox(marker)
    with TemporaryDirectory() as tmp:
        provider=provider_for(REGIONS[0],Path(tmp)); known=set()
        if mode=="prime":
            predecessor(provider)
            if identity.discover(provider) or box.allocation_intent(PLAN):raise PermissionError("startup intent consumed")
            print("JUDGE_REPLAY_PROBE_WATCHDOG_READY=true",flush=True);return
        if mode=="watch":
            start=live_job(marker);hard=start+timedelta(seconds=LEASE)
            fence=WatchdogFence(box,marker,SCOPE,hard-timedelta(seconds=CLEANUP))
            def placement(row,intent):
                if intent["region"] not in REGIONS or not 0<Decimal(intent["rate"])<=MAX_RATE or intent["deadline"]!=fence.deadline.isoformat():
                    raise PermissionError("watchdog placement differs")
                check(identity,row,intent["region"],Decimal(intent["rate"]))
            review=watch_until_closed(fence,identity,provider,check_placement=placement,cleanup_deadline=hard,
                log=lambda **row:print("JUDGE_WATCHDOG_EVENT="+json.dumps(row,sort_keys=True),flush=True))
            print("JUDGE_REPLAY_PROBE_WATCHDOG="+json.dumps(review,sort_keys=True),flush=True)
            if review["cleanup"] is not True or (review["known"] and not review["observed_live"]):raise SystemExit(1)
            return
        if mode!="controller":raise ValueError("unknown mode")
        stage="preflight";started=now();failure=None;result=None;setup=None;gateway_seconds=None;create_state="not_submitted";fence=None;hard=None
        try:
            audit.WATCHDOG_FILE=WORKFLOW
            hard=audit.active_watchdog(marker,lease_seconds=LEASE)
            deadline=hard-timedelta(seconds=CLEANUP)
            fence=WatchdogFence(box,marker,SCOPE,deadline)
            if (deadline-now()).total_seconds()<480:raise TimeoutError("insufficient remaining probe window")
            token=token_hex(32);print("::add-mask::"+token,flush=True)
            certificate,tls=new_session_tls(deadline);print("::add-mask::"+tls["ANVIL_TLS_KEY_B64"],flush=True)
            fixture_body=request_body(marker,token,tls,deadline,REGIONS[0])
            body=fixture_body
            validate_create_mounts(body)
            # Validate the exact submitted shape, including adapter-added identity fields;
            # only dummy values are needed and no credentials leave the controller.
            fixture={**body,"name":identity.name,"env":{**body["env"],"HEPHAESTUS_OPERATION_ID":identity.operation_id,
                "HEPHAESTUS_REQUEST_SHA256":"a"*64}}
            fixture["env"]={k:"fixture" for k in fixture["env"]}
            verify_schema(fixture)
            region,rate=preflight(provider,deadline)
            provider=provider_for(region,Path(tmp))
            if identity.discover(provider) or box.allocation_intent(PLAN):raise PermissionError("probe intent consumed")
            if (deadline-now()).total_seconds()<480:raise TimeoutError("insufficient window after schema verification")
            startup_deadline=min(deadline,now()+timedelta(seconds=STARTUP))
            body=request_body(marker,token,tls,deadline,region,startup_deadline)
            stage="independent_create_grant"
            request=fence.request(region,rate);fence.wait_grant(request)
            intent={"schema":"anvil.first-live-allocation-intent.v1","plan_ref":PLAN,"activation":marker,
                "placement":SCOPE,"region":region,"rate":str(rate),"deadline":deadline.isoformat()}
            def create():
                nonlocal create_state
                create_state="attempted"
                return provider._create_pod(body,operation_id=marker,gpu_type_ids=[GPU_SKU])
            stage="create";allocated=now()
            response=fence.allocate_once(request,intent=intent,check_job=lambda:live_job(marker),create=create)
            pid=response["id"]
            if not re.fullmatch(r"[A-Za-z0-9]{4,40}",pid):raise PermissionError("invalid pod ID")
            known.add(pid);create_state="acknowledged";print("JUDGE_REPLAY_PROBE_POD="+pid,flush=True)
            def read():
                fence.assert_live();return check(identity,provider.get_pod(pid),region,rate)
            live_job(marker);read()
            client=FencedGateway(pid,token,startup_deadline,certificate,read,fence=fence)
            stage="gateway_health";previous=None
            while now()<startup_deadline:
                h=health_probe(client)
                if h!=previous:print("JUDGE_REPLAY_PROBE_HEALTH="+json.dumps(h),flush=True);previous=h
                if h["reason"]=="ready":break
                time.sleep(2)
            else:raise TimeoutError("GPU gateway health unavailable")
            ready=now();gateway_seconds=(ready-allocated).total_seconds()
            stage="baked_setup"
            setup=client.execute_setup(b"{}",deadline=startup_deadline)
            if setup!={"source_sha256":SOURCE,"lock_sha256":LOCK,"setup_payload_sha256":MANIFEST}:raise PermissionError("baked setup differs")
            print("CTDE_GPU_BAKED_SETUP="+json.dumps({"verified":True,"gateway_seconds":gateway_seconds,
                "setup_seconds":(now()-ready).total_seconds()}),flush=True)
            stage="judge_likelihood_probe"
            client.deadline=deadline
            read()
            receipt=execute_and_retain(client,box,activation=marker,plan_ref=PLAN,pod_id=pid)
            evidence=receipt["evidence"]
            result={"receipt_ref":digest(receipt),"evidence":evidence,"actual_image_start":True,
                "setup_verified":True,"gateway_ready_seconds":gateway_seconds,
                "startup_total_seconds":(now()-allocated).total_seconds(),"image":IMAGE,"amd64":CHILD}
            print("JUDGE_FP32_V4_RESULT="+json.dumps(result,sort_keys=True),flush=True)
            if now()>=deadline:raise TimeoutError("probe deadline exceeded")
            if evidence["status"]!="completed":
                failure={"stage":stage,"type":"IncompleteDiagnostic","status":evidence["status"]}
            elif evidence["joint_backward_passed"] is not True or evidence["long_trajectory_covered"] is not True:
                failure={"stage":stage,"type":"CandidateNotQualified"}
        except Exception as e:
            failure={"stage":stage,"type":type(e).__name__}
            if isinstance(e,RunPodApiError):
                if e.status_code is not None:failure["http_status"]=e.status_code
                if e.rejection is not None:failure["provider_rejection"]=e.rejection.as_dict()
            if isinstance(e,WorkerOperationFailure):failure["worker"]=e.diagnostic
            print("JUDGE_REPLAY_PROBE_FAILURE="+json.dumps(failure),flush=True)
        finally:
            try:clean=identity.cleanup(provider,known_ids=known)
            except Exception as e:
                clean=False;failure={"stage":"cleanup","type":type(e).__name__}
            terminal={"activation":marker,"plan_ref":PLAN,"known":sorted(known),"cleanup":clean,"create_state":create_state,"failure":failure,
                "result":result,"baked_setup_verified":setup=={"source_sha256":SOURCE,"lock_sha256":LOCK,"setup_payload_sha256":MANIFEST},
                "gateway_ready_seconds":gateway_seconds,"elapsed_seconds":(now()-started).total_seconds(),"scope":SCOPE}
            box.publish_message("terminal-request",terminal)
            print("JUDGE_REPLAY_PROBE_TERMINAL="+json.dumps(terminal,sort_keys=True),flush=True)
            (Path(os.environ["RUNNER_TEMP"])/"judge-replay-probe.json").write_bytes(canonical_bytes(terminal))
        if fence is not None and hard is not None:
            review=independent_review(box,fence,known,create_state,hard)
            print("JUDGE_INDEPENDENT_FINAL_REVIEW="+json.dumps(review,sort_keys=True),flush=True)
        else:raise PermissionError("independent watchdog never admitted")
        if failure or not clean:raise SystemExit(1)
if __name__=="__main__":main(sys.argv[1])
