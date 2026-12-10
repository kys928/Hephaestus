"""One fresh, bounded Blackwell Judge likelihood qualification. No optimizer step or persistent export."""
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
ROOT=HERE.parents[1]
import anvil_ctde_sequential_control as campaign
IMAGE="ghcr.io/kys928/hephaestus-anvil-runtime@sha256:0080b5d24f1ec3014acf650b71322a4ee5a939be044eca5264f510a076479da5"
CHILD="sha256:ea0862e58fea453669b3111d557c5b5f8a3b39277bae2a802b6d29622738eecf"
MANIFEST="4dde94a80c0257b9655c81699bc266e037af29b4dcaa4c6faed53b36a086427e"
SOURCE="b5aa01f155832edd44b5ab1aa2d53f3a0b246584097ad7ea9f9c0725f20f6898"
LOCK="01dd1ff5af4241ac9b6f97f02009dcf21f30836fb3fa1687576eeece96d93c92"
WORKER=(HERE/"anvil-ctde-judge-replay-worker.py").read_bytes()
WORKFLOW="anvil-ctde-judge-replay-gpu.yml"
BASE="hephaestus-anvil-ctde-judge-replay"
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
APPROVAL=ROOT/"configs/research/anvil_ctde_judge_replay_launch.json"
SCOPE={"schema":"anvil.judge-replay-probe.scope.v1","campaign":"20261210-judge-likelihood-02",
    "image":IMAGE,"amd64":CHILD,"runtime_manifest":MANIFEST,"worker_sha256":sha256(WORKER).hexdigest(),
    "regions":list(REGIONS),"sku":GPU_SKU,"gpu_count":1,"disk_gb":DISK_GB,"global_volume":GLOBAL,
    "maximum_rate_usd":str(MAX_RATE),"maximum_usd":str(MAX_COST),"lease_seconds":LEASE,
    "startup_seconds":STARTUP,"maximum_pods":1,"role":"judge","optimizer_steps":0,
    "gradient_probe":True,"persistent_export":False,"protected_evaluation":False}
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

def predecessor(provider):
    no_previous_pod(provider)
    x=json.loads(campaign.CANDIDATE.read_bytes())["launch"]
    campaign.verify_startup_predecessor(x)
    campaign.verify_prior_capacity_attempt()
    campaign.verify_role_failure_predecessor()
    frozen=json.loads((ROOT/FAILURE_PATH).read_bytes())
    prior=mailbox(FAILURE_ACTIVATION)
    intent=prior.allocation_intent(FAILURE_PLAN)
    scope=campaign.validate_intent(intent,SequentialPodIdentity(FAILURE_ACTIVATION),FAILURE_PLAN,
        image=IMAGE,approved_regions=REGIONS)
    if not (scope["region"]=="EU-CZ-1" and intent["setup_payload_sha256"]==MANIFEST
        and prior.read_message("runtime")=={"activation":FAILURE_ACTIVATION,"plan_ref":FAILURE_PLAN,"pod_id":FAILURE_POD}
        and prior.read_message("terminal-request")==frozen["controller"]
        and prior.read_message("terminal-review")==frozen["watchdog"]):
        raise PermissionError("consumed likelihood-failure run not reconciled")
    try:provider.get_pod(FAILURE_POD)
    except RunPodApiError as e:
        if e.status_code!=404:raise
    else:raise PermissionError("previous likelihood-failure Pod remains")
    verify_previous_probe(provider)

def verify_previous_probe(provider):
    frozen=json.loads((ROOT/PRIOR_PROBE_PATH).read_bytes())
    prior=mailbox(PRIOR_PROBE_ACTIVATION)
    intent=prior.allocation_intent(PRIOR_PROBE_PLAN)
    t=frozen["controller"];w=frozen["watchdog"]
    if not (intent and intent["activation"]==t["activation"]==w["activation"]==PRIOR_PROBE_ACTIVATION
        and intent["plan_ref"]==t["plan_ref"]==w["plan_ref"]==PRIOR_PROBE_PLAN
        and digest(intent["placement"])==PRIOR_PROBE_PLAN
        and t["scope"]==intent["placement"] and t["baked_setup_verified"] is True
        and t["known"]==w["known"]==[PRIOR_PROBE_POD]
        and t["cleanup"] is True and w["cleanup"] is True and t["result"] is None
        and t["failure"]["worker"]["worker_exception"]=="FileNotFoundError"
        and prior.read_message("terminal-request")==t and prior.read_message("terminal-review")==w):
        raise PermissionError("previous consumed diagnostic not reconciled")
    try:provider.get_pod(PRIOR_PROBE_POD)
    except RunPodApiError as e:
        if e.status_code!=404:raise
    else:raise PermissionError("previous diagnostic Pod remains")

def require_source():
    import subprocess
    x=json.loads(APPROVAL.read_bytes())
    if set(x)!={"scope","authorized","qualified_source","cpu_run_id"} or x["scope"]!=SCOPE or x["authorized"] is not True:
        raise PermissionError("fresh exact probe approval absent")
    token=os.environ["GITHUB_TOKEN"]
    if not re.fullmatch(r"[a-f0-9]{40}",x["qualified_source"]) or type(x["cpu_run_id"]) is not int:raise PermissionError("invalid qualification")
    run=audit.read_json(audit.GITHUB+"/actions/runs/"+str(x["cpu_run_id"]),token)
    if not (run["conclusion"]=="success" and run["head_sha"]==x["qualified_source"] and run["event"]=="push"
        and run["head_branch"]=="feature/anvil-integration" and run["path"]==campaign.QUALIFICATION_WORKFLOW):
        raise PermissionError("exact qualified probe source absent")
    jobs=audit.read_json(audit.GITHUB+"/actions/runs/"+str(x["cpu_run_id"])+"/jobs",token)["jobs"]
    required={"original-r10-full-cpu-regression","integrity-and-activation-boundaries","anvil-retained-training-readiness","anvil-judge-likelihood-readiness"}
    if {j["name"] for j in jobs if j["conclusion"]=="success"}!=required or len(jobs)!=len(required):
        raise PermissionError("complete CPU qualification absent")
    changed=subprocess.check_output(["git","diff","--name-only",x["qualified_source"],"HEAD"],cwd=ROOT,text=True).splitlines()
    if set(changed)!={str(APPROVAL.relative_to(ROOT)),".github/workflows/"+WORKFLOW}:
        raise PermissionError("activation differs beyond exact two files")
    if (ROOT/".github/workflows"/WORKFLOW).read_bytes()!=(HERE/WORKFLOW).read_bytes():
        raise PermissionError("active probe workflow differs from qualified template")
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

def verify_result(r,pid):
    from math import isfinite,isclose
    from hephaestus.schemas.anvil_ctde import MAX_NEW_TOKENS
    if not (r.get("schema")=="anvil.judge-likelihood-probe.v1" and r.get("pod_id")==pid
        and r.get("gpu_name")==GPU_SKU and r.get("vram_bytes",0)>=90*1024**3 and r.get("compute_capability")==[12,0]
        and r.get("torch")=="2.8.0+cu128" and r.get("cuda")=="12.8" and r.get("global_mount_verified") is True
        and r.get("role")=="judge" and r.get("model_id")=="microsoft/Phi-4-mini-instruct"
        and r.get("revision")=="cfbefacb99257ffa30c83adab238a50856ac3083"
        and r.get("registry_ref")=="sha256:b48e3bb7cdc7f397cbdfb99384786c0d4b9c81e5ef0d404df6575f5a34a01b7d"
        and r.get("manifest_ref")=="sha256:8733d63099a9922863416cf50ad612cc3c3fcafd63404dc8c931f4cf92a63885"
        and r.get("staged_bytes")==7693941682 and r.get("staged_files")==11 and r.get("source_hashes_verified") is True
        and r.get("local_index_verified") is True and r.get("parameter_count",0)>0 and r.get("peak_cuda_bytes",0)>0
        and r.get("optimizer_steps")==0 and r.get("persistent_model_writes") is False
        and r.get("activation_checkpoint_layers",0)>0 and r.get("teacher_cache_bytes",0)>0
        and type(r.get("sample_tokens")) is int and 1<=r["sample_tokens"]<=MAX_NEW_TOKENS
        and all(re.fullmatch(r"sha256:[a-f0-9]{64}",r.get(k,"")) for k in ("policy_ref","sample_ref","scenario_ref","prefix_ref"))):
        raise PermissionError("Judge probe identity or evidence differs")
    old=r["old_logprob"];tol=max(.1,.002*r["sample_tokens"])
    if not isfinite(old) or old>1e-5 or r["tolerance"]!=tol:raise ValueError("sample likelihood differs")
    required={"same_cached_no_grad","same_full_no_grad","cold_cached_no_grad","cold_full_no_grad","cold_full_grad_no_checkpoint","production_full_grad_checkpointed"}
    rows=r["measurements"]
    if not required<=set(rows)<=required|{"cold_cached_grad_no_checkpoint"}:raise ValueError("incomplete replay matrix")
    for name,row in rows.items():
        value=row["logprob"];delta=None if value is None else abs(value-old)
        valid=delta is not None and isfinite(delta) and delta<=tol
        if row["within_tolerance"] is not valid or (delta is None and row["absolute_delta"] is not None) or (delta is not None and not isclose(delta,row["absolute_delta"],rel_tol=1e-12,abs_tol=1e-12)):
            raise ValueError("replay arithmetic differs")
        grad="no_grad" not in name
        if row["grad_enabled"] is not grad or row["requires_grad"] is not grad or (row["finite_nonzero_grad"] and not row["backward_executed"]):
            raise ValueError("gradient evidence differs")
    production=rows["production_full_grad_checkpointed"]
    qualified=production["within_tolerance"] and production["backward_executed"] and production["finite_nonzero_grad"]
    if r["production_replay_qualified"] is not qualified:raise ValueError("qualification flag differs")
    return qualified

def main(mode):
    for k,v in {"GITHUB_REPOSITORY":"kys928/Hephaestus","GITHUB_REF":"refs/heads/feature/anvil-integration",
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
            probe=client.execute("qualify",b"{}")
            qualified=verify_result(probe,pid)
            if now()>=deadline:raise TimeoutError("probe deadline exceeded")
            result={**probe,"actual_image_start":True,"setup_verified":True,"gateway_ready_seconds":gateway_seconds,
                "startup_total_seconds":(now()-allocated).total_seconds(),"image":IMAGE,"amd64":CHILD}
            print("JUDGE_REPLAY_PROBE_RESULT="+json.dumps(result,sort_keys=True),flush=True)
            if not qualified:failure={"stage":"judge_likelihood_probe","type":"LikelihoodReplayMismatch"}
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
