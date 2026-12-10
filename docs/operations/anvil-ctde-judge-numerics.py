"""Inactive one-shot Judge V3 numerical diagnostic. No production qualification or optimizer steps."""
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
from hephaestus.llm.anvil_judge_numerics_receipts import PHASES,PREFIX,collect_numerics
from hephaestus.llm.anvil_likelihood_diagnostics import validate_sample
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
IMAGE="ghcr.io/kys928/hephaestus-anvil-runtime@sha256:9c76451f7535146952b2bafc7a9d07f8804fac3770304068919f3fb256d08fb9"
CHILD="sha256:36dcc4bf86d9232f48a31c07a52e9e04acbf4941ae7e79ba71b3fe547578baa3"
MANIFEST="c9582aa39e541e86ba124bb955d2f0fd24625a70635c97d94811c44b3fece721"
SOURCE="a589f577b4f0d83e43091e91383a5fea30f5e06c7f96082492b540ee7ad8bc0a"
IMAGE_SOURCE="1ea371f20bbc1c891f15a2927f76452620958f11"
IMAGE_RUN=48641994897
IMAGE_BRANCH="research/anvil-judge-numerical-consistency-20261210"
BRANCH="repair/anvil-judge-v3-admission-20261210"
LOCK="01dd1ff5af4241ac9b6f97f02009dcf21f30836fb3fa1687576eeece96d93c92"
WORKER=(HERE/"anvil-ctde-judge-numerics-worker.py").read_bytes()
WORKFLOW="anvil-ctde-judge-numerics-gpu.yml"
BASE="hephaestus-anvil-ctde-judge-numerics"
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
APPROVAL=ROOT/"configs/research/anvil_ctde_judge_numerics_launch.json"
SCOPE={"schema":"anvil.judge-numerics.scope.v1","campaign":"20261210-judge-numerics-01",
    "image":IMAGE,"amd64":CHILD,"runtime_manifest":MANIFEST,"worker_sha256":sha256(WORKER).hexdigest(),
    "regions":list(REGIONS),"sku":GPU_SKU,"gpu_count":1,"disk_gb":DISK_GB,"global_volume":GLOBAL,
    "maximum_rate_usd":str(MAX_RATE),"maximum_usd":str(MAX_COST),"lease_seconds":LEASE,
    "startup_seconds":STARTUP,"maximum_pods":1,"role":"judge","optimizer_steps":0,
    "gradient_probe":True,"persistent_export":False,"protected_evaluation":False,
    "image_source":IMAGE_SOURCE,"image_run_id":IMAGE_RUN,"matrix":["bf16_sdpa","bf16_eager","fp32_sdpa","fp32_eager"],"fresh_candidate_token_cap":32,"production_qualification":False}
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

V2_ACTIVATION="d5553406805fbaee1a9d8128d7b393d76cc57923"
V2_PLAN="sha256:3b6ee70b989874717e83473d4ab998d386b88639366f0349c184d89484040fc2"
V2_POD="zk90q57l4bm7si"
V2_SAMPLE="sha256:1038afd55245616600b5a20c70597002f8adc14fb031b04fe00365d49d704e37"
V2_RECEIPT="sha256:5bf8aef5f9fca3ed0560e1dce08412fed2b2aa508dfb60af72c569c8e2d89112"
V2_PATH="docs/evidence/anvil-ctde-judge-v2-mismatch-20261210/frozen-result.json"

def verify_previous_v2(provider,box,frozen):
    if frozen.get("schema")!="anvil.judge-v2-failed-result.v1" or frozen.get("run_id")!=48636054283:
        raise PermissionError("prior V2 run differs")
    t=frozen["controller"];w=frozen["watchdog"];intent=box.allocation_intent(V2_PLAN)
    if not (intent and intent["activation"]==t["activation"]==w["activation"]==V2_ACTIVATION
            and intent["plan_ref"]==t["plan_ref"]==w["plan_ref"]==V2_PLAN
            and digest(intent["placement"])==V2_PLAN and t["scope"]==intent["placement"]
            and intent["region"] in t["scope"]["regions"] and 0<Decimal(intent["rate"])<=Decimal(t["scope"]["maximum_rate_usd"])
            and t["known"]==w["known"]==[V2_POD] and t["cleanup"] is True and w["cleanup"] is True
            and t["baked_setup_verified"] is True and t["failure"]=={"stage":"judge_likelihood_probe","type":"LikelihoodReplayMismatch"}
            and box.read_message("terminal-request")==t and box.read_message("terminal-review")==w):
        raise PermissionError("prior V2 custody differs")
    receipt=box.read_message("telemetry-000000")
    if (digest(receipt)!=V2_RECEIPT or t["result"]["receipt_ref"]!=V2_RECEIPT
            or receipt!={"schema":"anvil.judge-controller-receipt.v2","activation":V2_ACTIVATION,
                         "plan_ref":V2_PLAN,"pod_id":V2_POD,"evidence":t["result"]["evidence"]}):
        raise PermissionError("prior V2 numeric receipt differs")
    e=receipt["evidence"]
    raw={k:e[k] for k in ("schema","status","sample","phase_receipts","result")}
    verified=verify_v2_envelope(raw,V2_POD)
    if verified!=e or e["status"]!="completed" or e["production_replay_qualified"] is not False or e["sample"]["sample_ref"]!=V2_SAMPLE:
        raise PermissionError("prior V2 scientific evidence differs")
    try:provider.get_pod(V2_POD)
    except RunPodApiError as exc:
        if exc.status_code!=404:raise
    else:raise PermissionError("prior V2 Pod remains")

def predecessor(provider):
    historical=runpy.run_path(str(HERE/"anvil-ctde-judge-replay-v2.py"))
    historical["predecessor"](provider)
    frozen=json.loads((ROOT/V2_PATH).read_bytes())
    verify_previous_v2(provider,mailbox(V2_ACTIVATION),frozen)

def verify_numerics(envelope,pod_id):
    """Independently verify bounded complete or partial numerical evidence."""
    import math
    keys={"schema","status","phase_receipts","sample","result"}
    if not isinstance(envelope,dict) or envelope.get("schema")!="anvil.judge-numerics-envelope.v1":
        raise ValueError("invalid envelope")
    status=envelope.get("status")
    if status not in ("completed","timeout","worker_failed") or set(envelope)!=(keys|({"failure"} if status=="worker_failed" else set())):
        raise ValueError("invalid envelope shape")
    sample=envelope["sample"];rows=envelope["phase_receipts"];result=envelope["result"]
    if sample is not None:validate_sample(sample)
    if not isinstance(rows,list) or len(rows)>2*len(PHASES) or (rows and sample is None):
        raise ValueError("unbound numerical phase receipts")
    # Reuse the already baked strict numeric parser without admitting extra fields.
    rows=collect_numerics("\n".join(PREFIX+json.dumps(row,allow_nan=False) for row in rows))
    if len(rows)!=len(envelope["phase_receipts"]):raise ValueError("phase parse differs")
    same=sample is not None and sample["sample_ref"]==V2_SAMPLE
    n=sample["sample_tokens"] if sample else 0
    trace=[i for i in (1,13,16,17,19,31) if i<=n] if same else sorted({1,n//2+1,n}) if n else []
    completed={}
    for i,row in enumerate(rows):
        m=row["memory"]
        if m["total_bytes"]<90*1024**3 or m["total_bytes"]!=rows[0]["memory"]["total_bytes"]:
            raise ValueError("GPU memory identity differs")
        if i%2:
            if any(m[k]<rows[i-1]["memory"][k] for k in ("peak_allocated_bytes","peak_reserved_bytes")):
                raise ValueError("phase peak regressed")
            d=row["data"];phase=row["phase"];completed[phase]=d
            if phase!="fresh_candidate":
                if len(d["cached_terms"])!=n:raise ValueError("sample length differs")
                if phase!="original" and {(r["layer"],r["position"]) for r in d["layer_differences"]}!={(l,p) for l in range(32) for p in trace}:
                    raise ValueError("incomplete exact layer trace")
    if "original" in completed and abs(completed["original"]["cached_total"]-sample["old_logprob"])>sample["tolerance"]:
        raise ValueError("original cached replay differs from sampled policy")
    candidate=completed.get("fresh_candidate")
    candidate_pass=False
    if candidate is not None:
        chosen=next((completed[p] for p in PHASES[1:5] if completed[p]["absolute_delta"]<=sample["tolerance"]),None)
        expected=("full",chosen["precision"],chosen["attention"]) if chosen else ("prefix","bf16",completed["original"]["attention"])
        if (candidate["mode"],candidate["precision"],candidate["attention"])!=expected:
            raise PermissionError("candidate selection differs")
        if candidate["sampled_total"]>1e-5 or candidate["replay_total"]>1e-5 or candidate["checkpoint_layers"]!=(32 if candidate["mode"]=="full" else 0):
            raise ValueError("invalid candidate likelihood or checkpoints")
        if candidate["finite_nonzero_grad"] and candidate["gradient_tensor_count"]<=0:
            raise ValueError("gradient count absent")
        candidate_pass=bool(candidate["within_tolerance"] and candidate["backward_executed"] and candidate["finite_nonzero_grad"])
    admitted={"schema":envelope["schema"],"status":status,"sample":sample,"phase_receipts":rows,
              "result":None,"same_v2_sample":same,"candidate_backward_passed":False,"production_qualified":False}
    if status!="completed":
        if result is not None:raise ValueError("partial result cannot claim completion")
        if status=="worker_failed":
            if not isinstance(envelope["failure"],dict):raise ValueError("invalid failure")
            admitted["failure"]=WorkerOperationFailure("qualify",{"detail":envelope["failure"]}).diagnostic
        return admitted
    expected={k:v for k,v in IDENTITY.items() if k not in ("schema","alternate")}
    expected.update(schema="anvil.judge-numerics.v1",pod_id=pod_id,adapter_sha256=JUDGE_ADAPTER_SHA256,
                    policy_ref=sample["policy_ref"] if sample else None,sample_ref=sample["sample_ref"] if sample else None,
                    same_v2_sample=same,trace_positions=trace,parameter_count=3836021760)
    if sample is None or len(rows)!=2*len(PHASES) or not isinstance(result,dict) or set(result)!=set(expected)|{"vram_bytes"}:
        raise ValueError("incomplete final identity")
    if any(type(result[k]) is not type(v) or result[k]!=v for k,v in expected.items()):
        raise PermissionError("certified identity differs")
    if type(result["vram_bytes"]) is not int or result["vram_bytes"]<90*1024**3 or abs(result["vram_bytes"]-rows[0]["memory"]["total_bytes"])>1024**3:
        raise ValueError("GPU identity differs")
    admitted.update(result=result,candidate_backward_passed=candidate_pass)
    return admitted

def execute_and_retain(client,box,*,activation,plan_ref,pod_id):
    intent=box.allocation_intent(plan_ref)
    if not (intent and intent["activation"]==activation and intent["plan_ref"]==plan_ref and digest(intent["placement"])==plan_ref):
        raise PermissionError("unconsumed or differing allocation intent")
    evidence=verify_numerics(client.execute("qualify",b"{}"),pod_id)
    receipt={"schema":"anvil.judge-numerics-controller-receipt.v1","activation":activation,
             "plan_ref":plan_ref,"pod_id":pod_id,"evidence":evidence}
    box.publish_message("telemetry-000000",receipt)
    if box.read_message("telemetry-000000")!=receipt:raise PermissionError("receipt readback differs")
    return receipt

def require_image_source():
    import subprocess
    subprocess.run(["git","diff","--quiet",IMAGE_SOURCE,"HEAD","--",*campaign.SOURCE_PATHS],cwd=ROOT,check=True)
    subprocess.run(["git","diff","--quiet",IMAGE_SOURCE,"HEAD","--","docs/operations/anvil-ctde-judge-numerics-worker.py"],cwd=ROOT,check=True)
    token=os.environ["GITHUB_TOKEN"]
    run=audit.read_json(audit.GITHUB+"/actions/runs/"+str(IMAGE_RUN),token)
    if not (run["conclusion"]=="success" and run["head_sha"]==IMAGE_SOURCE and run["head_branch"]==IMAGE_BRANCH
            and run["event"]=="push" and run["path"]==campaign.QUALIFICATION_WORKFLOW):
        raise PermissionError("exact image build/pull run not qualified")
    jobs=audit.read_json(audit.GITHUB+"/actions/runs/"+str(IMAGE_RUN)+"/jobs",token)["jobs"]
    required={"integrity-and-activation-boundaries","original-r10-full-cpu-regression",
              "anvil-judge-numerics-cpu","anvil-judge-numerics-image-build","anvil-judge-numerics-image-pull"}
    if {j["name"] for j in jobs if j["conclusion"]=="success"}!=required:
        raise PermissionError("complete image qualification absent")
    expected={149500454835:"anvil-judge-numerics-image-build",149502819995:"anvil-judge-numerics-image-pull"}
    if {j["id"]:j["name"] for j in jobs if j["id"] in expected and j["conclusion"]=="success"}!=expected:
        raise PermissionError("image build or independent pull job differs")

def require_source():
    import subprocess
    x=json.loads(APPROVAL.read_bytes())
    if set(x)!={"scope","authorized","qualified_source","cpu_run_id"} or x["scope"]!=SCOPE or x["authorized"] is not True:
        raise PermissionError("fresh exact V3 probe approval absent")
    require_image_source()
    token=os.environ["GITHUB_TOKEN"]
    if not re.fullmatch(r"[a-f0-9]{40}",x["qualified_source"]) or type(x["cpu_run_id"]) is not int:
        raise PermissionError("invalid qualification")
    run=audit.read_json(audit.GITHUB+"/actions/runs/"+str(x["cpu_run_id"]),token)
    if not (run["conclusion"]=="success" and run["head_sha"]==x["qualified_source"] and run["event"]=="push"
            and run["head_branch"]==BRANCH and run["path"]==campaign.QUALIFICATION_WORKFLOW):
        raise PermissionError("exact qualified V3 source absent")
    jobs=audit.read_json(audit.GITHUB+"/actions/runs/"+str(x["cpu_run_id"])+"/jobs",token)["jobs"]
    required={"original-r10-full-cpu-regression","integrity-and-activation-boundaries","anvil-judge-v3-admission"}
    if {j["name"] for j in jobs if j["conclusion"]=="success"}!=required:
        raise PermissionError("complete V3 CPU admission absent")
    changed=subprocess.check_output(["git","diff","--name-only",x["qualified_source"],"HEAD"],cwd=ROOT,text=True).splitlines()
    if set(changed)!={str(APPROVAL.relative_to(ROOT)),".github/workflows/"+WORKFLOW}:
        raise PermissionError("activation differs beyond exact two files")
    if (ROOT/".github/workflows"/WORKFLOW).read_bytes()!=(HERE/WORKFLOW).read_bytes():
        raise PermissionError("active V3 workflow differs from qualified template")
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
            jobs=audit.read_json(audit.GITHUB+"/actions/runs/"+os.environ["GITHUB_RUN_ID"]+"/jobs",os.environ["GITHUB_TOKEN"])["jobs"]
            start=datetime.fromisoformat(next(j["started_at"] for j in jobs if j["name"]=="watchdog" and j["status"]=="in_progress").replace("Z","+00:00"))
            try:
                while now()<start+timedelta(seconds=LEASE-CLEANUP):
                    rows=identity._known_live(provider,known)
                    intent=box.allocation_intent(PLAN)
                    if rows:
                        if len(rows)!=1 or not intent or intent["activation"]!=marker or intent["placement"]!=SCOPE or not 0<Decimal(intent["rate"])<=MAX_RATE or datetime.fromisoformat(intent["deadline"])>start+timedelta(seconds=LEASE-CLEANUP):raise PermissionError("unexpected probe resource")
                        check(identity,rows[0],intent["region"],Decimal(intent["rate"]))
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
                print("JUDGE_REPLAY_PROBE_WATCHDOG="+json.dumps(result,sort_keys=True),flush=True)
            if not clean:raise SystemExit(1)
            return
        if mode!="controller":raise ValueError("unknown mode")
        stage="preflight";started=now();failure=None;result=None;setup=None;gateway_seconds=None
        try:
            audit.WATCHDOG_FILE=WORKFLOW
            hard=audit.active_watchdog(marker,lease_seconds=LEASE)
            deadline=hard-timedelta(seconds=CLEANUP)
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
            box.consume_allocation(PLAN,{"schema":"anvil.first-live-allocation-intent.v1","plan_ref":PLAN,"activation":marker,
                "placement":SCOPE,"region":region,"rate":str(rate),"deadline":deadline.isoformat()})
            stage="create";allocated=now()
            response=provider._create_pod(body,operation_id=marker,gpu_type_ids=[GPU_SKU])
            pid=response["id"]
            if not re.fullmatch(r"[A-Za-z0-9]{4,40}",pid):raise PermissionError("invalid pod ID")
            known.add(pid);print("JUDGE_REPLAY_PROBE_POD="+pid,flush=True)
            def read():return check(identity,provider.get_pod(pid),region,rate)
            read()
            client=DirectAnvilGatewayClient(pid,token,startup_deadline,certificate,read)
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
            print("JUDGE_NUMERICS_V3_RESULT="+json.dumps(result,sort_keys=True),flush=True)
            if now()>=deadline:raise TimeoutError("probe deadline exceeded")
            if evidence["status"]!="completed":
                failure={"stage":stage,"type":"IncompleteDiagnostic","status":evidence["status"]}
            elif evidence["candidate_backward_passed"] is not True:
                failure={"stage":stage,"type":"CandidateNotQualified"}
        except Exception as e:
            failure={"stage":stage,"type":type(e).__name__}
            if isinstance(e,RunPodApiError) and e.status_code is not None:failure["http_status"]=e.status_code
            if isinstance(e,WorkerOperationFailure):failure["worker"]=e.diagnostic
            print("JUDGE_REPLAY_PROBE_FAILURE="+json.dumps(failure),flush=True)
        finally:
            clean=identity.cleanup(provider,known_ids=known)
            terminal={"activation":marker,"plan_ref":PLAN,"known":sorted(known),"cleanup":clean,"failure":failure,
                "result":result,"baked_setup_verified":setup=={"source_sha256":SOURCE,"lock_sha256":LOCK,"setup_payload_sha256":MANIFEST},
                "gateway_ready_seconds":gateway_seconds,"elapsed_seconds":(now()-started).total_seconds(),"scope":SCOPE}
            box.publish_message("terminal-request",terminal)
            print("JUDGE_REPLAY_PROBE_TERMINAL="+json.dumps(terminal,sort_keys=True),flush=True)
            (Path(os.environ["RUNNER_TEMP"])/"judge-replay-probe.json").write_bytes(canonical_bytes(terminal))
        if failure or not clean:raise SystemExit(1)
if __name__=="__main__":main(sys.argv[1])
