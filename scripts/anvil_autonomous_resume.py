"""One-use, independently supervised provider adapter for the frozen Anvil resume.

No paid entry point is active until an exact, previously CPU-qualified source
has an owner activation and a separate active watchdog. Never retry create or
start. Existing recovery data and older Pods are never deleted.
"""
from datetime import timedelta
from decimal import Decimal
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from secrets import token_hex
import subprocess
import sys
import tempfile
import time
from urllib.error import HTTPError

sys.path.insert(0,str(Path(__file__).resolve().parent))
import anvil_resume_scope as s
import anvil_global_audit_control as audit
from anvil_ctde_registry import verify_public_image
from hephaestus.infrastructure.secrets import EnvironmentSecretsProvider
from hephaestus.providers.runpod.anvil_live_lease import AnvilPodIdentity
from hephaestus.providers.runpod.anvil_live_retention import AnvilRetainedWriter
from hephaestus.providers.runpod.anvil_live_transport import DirectAnvilGatewayClient, new_session_tls
from hephaestus.providers.runpod.config import RunPodConfig
from hephaestus.providers.runpod.cost_intelligence import ReadOnlyRunPodPricing, usd
from hephaestus.providers.runpod.execution import RunPodExecutionAdapter, RunPodApiError, validate_create_mounts
from hephaestus.providers.runpod.global_volume import GlobalVolumeConfig
from hephaestus.providers.runpod.storage import RunPodNetworkVolumeStorage
from hephaestus.storage.filesystem import FileSystemArtifactStore
from hephaestus.storage.verified import read_verified_json

ROOT=Path(__file__).resolve().parents[1]
GATEWAY=ROOT/"scripts/anvil_resume_worker_gateway.py"
LAUNCHER=ROOT/"scripts/anvil_ctde_manual_train.py"
BASE_NAME="hephaestus-anvil-resume"
PRIOR=("hp7ewof1mq7c3o","uy1vanfa2xicf9")
PREFIXES=("hephaestus-anvil-ctde-","hephaestus-anvil-distributed-","hephaestus-anvil-image-pull-", BASE_NAME+"-")
STEPS={"supervisor-contracts","qualified-image-worker"}

def log(name, data):
    print(name+"="+json.dumps(data,sort_keys=True),flush=True)

class ResumeIdentity(AnvilPodIdentity):
    @property
    def name(self):
        return BASE_NAME+"-"+self.operation_id[:32]

    def qualified(self, pod, intent):
        self.owned(pod)
        gpu=pod.get("gpu") or {}
        env=pod["env"]
        return (pod.get("cloud")=="SECURE" and pod.get("dataCenterId")==intent["region"]
                and env.get("ANVIL_RESUME_REGION")==intent["region"]
                and gpu.get("id")==s.GPU and gpu.get("count")==1
                and pod.get("image")==s.IMAGE and pod.get("disk")==s.DISK
                and pod.get("mounts")==GlobalVolumeConfig(s.GLOBAL).mounts()
                and pod.get("entrypoint")==["python","-u"]
                and pod.get("cmd")==["-c",GATEWAY.read_text()]
                and env.get("ANVIL_RESUME_DEADLINE")==intent["deadline"]
                and env.get("ANVIL_RESUME_RATE")==intent["rate"]
                and sha256(str(env.get("ANVIL_RESUME_TOKEN","")).encode()).hexdigest()==intent["token_hash"]
                and sha256(str(env.get("ANVIL_TLS_CERT_B64","")).encode()).hexdigest()==intent["cert_hash"]
                and sha256(str(env.get("ANVIL_TLS_KEY_B64","")).encode()).hexdigest()==intent["key_hash"]
                and 0<usd(pod.get("costPerHr",pod.get("cost")))+s.DISK_MARGIN<=Decimal(intent["rate"]))

def config():
    return RunPodConfig(s.JOURNAL_REGION,s.REGIONAL,"https://s3api-eu-cz-1.runpod.io","https://api.runpod.io/v2")

def bind_services(marker, root):
    cfg=config()
    secrets=EnvironmentSecretsProvider()
    storage=RunPodNetworkVolumeStorage.from_boto3(cfg,secrets)
    storage.head_volume()
    return (RunPodExecutionAdapter(cfg,secrets,state_root=root/"provider"),
            AnvilRetainedWriter(storage.client,s.REGIONAL,marker))

def require_qualification(doc):
    s.validate_activation(doc,os.environ)
    head=os.environ["GITHUB_SHA"]
    def git(*args):
        return subprocess.check_output(["git",*args],cwd=ROOT,text=True).strip()
    if git("rev-parse","HEAD")!=head:
        raise PermissionError("checkout differs from activation")
    token=os.environ["GITHUB_TOKEN"]
    rid=doc["qualification_run_id"]
    run=audit.read_json(audit.GITHUB+"/actions/runs/"+str(rid),token)
    qualified=doc["qualified_source"]
    if (run["head_sha"]!=qualified or run["head_branch"]!=s.BRANCH or run["event"]!="push"
            or run["path"]!=".github/workflows/"+s.QUALIFY or run["conclusion"]!="success"
            or run["run_attempt"]!=1):
        raise PermissionError("exact CPU qualification not successful")
    jobs=audit.read_json(audit.GITHUB+"/actions/runs/"+str(rid)+"/jobs",token)["jobs"]
    if len(jobs)!=len(STEPS) or {j["name"] for j in jobs if j["conclusion"]=="success"}!=STEPS:
        raise PermissionError("missing exact independent CPU/image jobs")
    workflow=".github/workflows/"+s.WORKFLOW
    if (ROOT/workflow).read_bytes()!=(ROOT/"docs/operations"/s.WORKFLOW).read_bytes():
        raise PermissionError("active workflow differs from qualified inactive template")
    # Only the activation record and reviewed inactive workflow may be added.
    if set(git("diff","--name-status",qualified,head).splitlines())!={"A\t"+workflow,"A\t"+s.APPROVAL}:
        raise PermissionError("unqualified activation changes")
    changed=set(git("diff","--name-only",s.SOURCE,qualified,"--","src","scripts","configs/models",
                    "requirements-anvil-live.lock","deploy/anvil-runtime.Dockerfile").splitlines())
    if changed!={"scripts/anvil_resume_scope.py","scripts/anvil_resume_worker_gateway.py","scripts/anvil_autonomous_resume.py"}:
        raise PermissionError("unexpected frozen worker or provider source changes")

def prior_safe(provider, identity, *, allow_own=False):
    for pod_id in PRIOR:
        try: row=provider.get_pod(pod_id)
        except RunPodApiError as e:
            if e.status_code==404: continue
            raise
        # The operator's stopped Pod must not be deleted or reused. A prior
        # live/ambiguous state, or contradictory runtime data, blocks launch.
        statuses=[row[k] for k in ("desiredStatus","status") if row.get(k) is not None]
        if not statuses or any(str(v).upper() not in ("EXITED","STOPPED","TERMINATED") for v in statuses) or row.get("runtime"):
            raise PermissionError("previous operator Pod not conclusively stopped")
    for row in provider.list_pods():
        name=str(row.get("name",""))
        if name.startswith(PREFIXES):
            if allow_own and name==identity.name:
                continue  # checked through exact authenticated identity below
            raise PermissionError("competing Anvil Pod remains")

class PlacementUnavailable(PermissionError):
    """No admitted live placement; safe to reselect only before any allocation intent."""


def live_admission(provider,identity,pricing=None,*,selected_region=None,excluded_regions=()):
    pricing=pricing or ReadOnlyRunPodPricing(bearer_token=os.environ["RUNPOD_API_KEY"])
    base="https://api.runpod.io/v2"
    if pricing._request(base+"/global-volumes/"+s.GLOBAL,"GET",None).get("id")!=s.GLOBAL:
        raise PermissionError("approved Global volume unavailable")
    if selected_region is not None and not s.valid_region(selected_region):
        raise PermissionError("placement invalid or excluded")
    account=pricing.account()
    if selected_region is None:
        catalog=pricing._request(base+"/catalog/datacenters?include=GPU_AVAILABILITY","GET",None)
        rows=catalog.get("dataCenters") if isinstance(catalog,dict) else None
        if not isinstance(rows,list) or not rows or any(not isinstance(row,dict) for row in rows):
            raise PermissionError("live datacenter catalog unavailable")
        ids=[row.get("id") for row in rows]
        if any(not isinstance(region,str) for region in ids) or len(set(ids))!=len(ids):
            raise PermissionError("invalid or duplicate catalog datacenter identity")
        rows=[row for row in rows if s.valid_region(row["id"]) and row["id"] not in excluded_regions]
    else:
        row=pricing._request(base+"/catalog/datacenters/"+selected_region+"?include=GPU_AVAILABILITY","GET",None)
        if not isinstance(row,dict) or row.get("id")!=selected_region:
            raise PermissionError("datacenter identity differs")
        rows=[row]
    candidates=[]
    observations=[]
    for row in rows:
        region=row["id"]
        stock_rows=row.get("gpuAvailability")
        if not isinstance(stock_rows,list) or any(not isinstance(q,dict) for q in stock_rows):
            observations.append({"region":region,"reason":"stock_unknown"})
            continue
        hits=[q for q in stock_rows if q.get("id")==s.GPU and q.get("availability") in ("HIGH","MEDIUM","LOW")]
        if len(hits)!=1:
            observations.append({"region":region,"reason":"stock_unavailable"})
            continue
        stock=hits[0]["availability"]
        quote=pricing.quote_gpu(gpu_id=s.GPU,datacenter_id=region)
        try:
            rate=s.admit_quote(account,quote,True,region=region)
        except PermissionError as exc:
            reason=str(exc)
            if reason not in ("gpu_or_cloud_or_region_or_stock_mismatch","invalid_price","rate_exceeds_approval",
                              "autopay_not_disabled","invalid_funding_observation","prepaid_funding_insufficient"):
                reason="admission_rejected"
            observations.append({"region":region,"stock":stock,"admitted":False,"reason":reason,
                                 "quoted_rate":str(quote.price_usd_per_hour+s.DISK_MARGIN)})
            continue
        observations.append({"region":region,"stock":stock,"rate":str(rate)})
        candidates.append((rate,{"HIGH":0,"MEDIUM":1,"LOW":2}[stock],region))
    log("ANVIL_RESUME_PLACEMENT_CATALOG",observations)
    if not candidates:
        raise PlacementUnavailable("no funded in-scope Global placement")
    rate,_,region=min(candidates)
    prior_safe(provider,identity)
    return region,rate

def message(box,name):
    try: return box.read_message(name)
    except FileNotFoundError: return None

def ready_record(identity,start,run_id):
    return {"schema":"anvil.autonomous-resume-watchdog-ready.v1","activation":identity.marker,
            "plan_ref":s.PLAN_REF,"run_id":str(run_id),"started":start.isoformat(),
            "hard_deadline":(start+timedelta(seconds=s.LEASE)).isoformat()}

def watchdog_started(identity):
    audit.WATCHDOG_FILE=s.WORKFLOW
    hard=audit.active_watchdog(identity.marker,lease_seconds=s.LEASE)
    return hard-timedelta(seconds=s.LEASE)

def current_watchdog_job(*, require_watch=False):
    jobs=audit.read_json(audit.GITHUB+"/actions/runs/"+os.environ["GITHUB_RUN_ID"]+"/jobs",os.environ["GITHUB_TOKEN"])["jobs"]
    matches=[j for j in jobs if j["name"]=="watchdog" and j["status"]=="in_progress"]
    if len(matches)!=1:
        raise PermissionError("independent watchdog job not unique")
    if require_watch and not any(step["name"]=="Watch for exact audit Pod" and step["status"]=="in_progress"
                                 for step in matches[0].get("steps",[])):
        raise PermissionError("watchdog monitoring step not active")
    return s.parse_time(matches[0]["started_at"])

def validate_ready(box,identity,start,run_id):
    expected=ready_record(identity,start,run_id)
    if message(box,"ready")!=expected or message(box,"watchdog-abort") is not None:
        raise PermissionError("watchdog ready receipt absent, different, or aborted")
    return expected

def validate_intent(intent,identity,ready):
    if (not intent or intent.get("schema")!="anvil.first-live-allocation-intent.v1"
            or intent.get("plan_ref")!=s.ALLOCATION_REF or intent.get("scope_ref")!=s.PLAN_REF
            or not s.valid_region(intent.get("region")) or intent.get("activation")!=identity.marker
            or intent.get("operation_id")!=identity.operation_id or intent.get("ready")!=ready
            or intent.get("image")!=s.IMAGE or intent.get("recovery_id")!=s.RECOVERY
            or intent.get("gateway_sha256")!=sha256(GATEWAY.read_bytes()).hexdigest()
            or any(not re.fullmatch(r"[a-f0-9]{64}",str(intent.get(k,""))) for k in ("token_hash","cert_hash","key_hash"))
            or not 0<Decimal(intent["rate"])<=s.RATE):
        raise PermissionError("unexpected durable one-use intent")
    start=s.parse_time(ready["started"])
    hard=s.parse_time(ready["hard_deadline"])
    work=s.parse_time(intent["deadline"])
    create=s.parse_time(intent["create_at"])
    startup=s.parse_time(intent["startup_deadline"])
    if (hard!=start+timedelta(seconds=s.LEASE) or work!=hard-timedelta(seconds=s.CLEANUP)
            or not start<=create<=start+timedelta(seconds=300)
            or (work-create).total_seconds()<s.MIN_WORK
            or startup!=min(work,create+timedelta(seconds=s.STARTUP))):
        raise PermissionError("intent exceeds the approved watchdog window")
    return intent

def grant_record(identity,intent,at):
    return {"activation":identity.marker,"plan_ref":s.PLAN_REF,
            "intent_ref":s.digest(intent),"granted_at":at.isoformat()}

def grant_storage_retry(exc,operation):
    response=getattr(exc,"response",{})
    if not isinstance(response,dict): response={}
    code=str(response.get("Error",{}).get("Code",""))
    status=response.get("ResponseMetadata",{}).get("HTTPStatusCode")
    safe_code=code if re.fullmatch(r"[A-Za-z0-9_]{1,60}",code) else "unknown"
    safe_status=status if type(status) is int and 100<=status<=599 else None
    transient=(code in {"SlowDown","RequestTimeout","RequestTimeoutException","InternalError","InternalFailure",
                        "ServiceUnavailable","Throttling","ThrottlingException","TooManyRequestsException",
                        "429","500","502","503","504"}
               or safe_status in {429,500,502,503,504}
               or isinstance(exc,(TimeoutError,ConnectionError)))
    log("ANVIL_RESUME_GRANT_STORAGE_ERROR",{"operation":operation,"code":safe_code,
                                          "http_status":safe_status,"retryable":transient})
    return transient


def refusal_record(identity,intent,at):
    return {**grant_record(identity,intent,at),"accepted":False,"reason":"placement_unavailable"}


def await_grant(box,identity,intent,*,slot=0,clock,pause):
    if type(slot) is not int or not 0<=slot<4: raise PermissionError("invalid placement grant slot")
    request_name=f"slot-{slot}-grant-request"
    grant_name=f"slot-{slot}-grant"
    # Reuse the same canonical message and one trusted writer. Retrying
    # metadata reads/readback is not a GPU create retry. Never reinterpret
    # permission/authentication failures as an absent grant or abort record.
    limit=min(s.parse_time(intent["startup_deadline"]),clock()+timedelta(seconds=90),
              s.parse_time(intent["ready"]["hard_deadline"])-timedelta(seconds=s.CLEANUP+s.MIN_WORK))
    def bounded(operation,fn):
        while clock()<limit:
            try: return fn()
            except Exception as exc:
                if not grant_storage_retry(exc,operation): raise
                pause(min(2,max(0,(limit-clock()).total_seconds())))
        raise TimeoutError("bounded watchdog mailbox retry expired")
    bounded("publish_exact_request",lambda:box.publish_message(request_name,intent))
    while clock()<limit:
        grant=bounded("read_grant",lambda:message(box,grant_name))
        if bounded("read_abort",lambda:message(box,"watchdog-abort")) is not None:
            raise PermissionError("watchdog refused create")
        if grant is not None:
            at=s.parse_time(grant["granted_at"])
            if (grant not in (grant_record(identity,intent,at),refusal_record(identity,intent,at))
                    or not s.parse_time(intent["create_at"])<=at<=clock()
                    or (clock()-at).total_seconds()>90 or clock()>=limit):
                raise PermissionError("stale or different watchdog create grant")
            if grant==refusal_record(identity,intent,at):
                raise PlacementUnavailable("watchdog refused this unavailable placement")
            return at
        pause(min(2,max(0,(limit-clock()).total_seconds())))
    raise TimeoutError("independent watchdog did not grant create")

def make_request(identity,ready,rate,work,now,token,tls,*,region):
    if not s.valid_region(region): raise PermissionError("invalid or excluded placement")
    startup=min(work,now+timedelta(seconds=s.STARTUP))
    intent={"schema":"anvil.first-live-allocation-intent.v1","plan_ref":s.ALLOCATION_REF,
            "scope_ref":s.PLAN_REF,"region":region,
            "activation":identity.marker,"operation_id":identity.operation_id,"ready":ready,
            "recovery_id":s.RECOVERY,"image":s.IMAGE,"rate":str(rate),"deadline":work.isoformat(),
            "create_at":now.isoformat(),"startup_deadline":startup.isoformat(),
            "gateway_sha256":sha256(GATEWAY.read_bytes()).hexdigest(),
            "token_hash":sha256(token.encode()).hexdigest(),
            "cert_hash":sha256(tls["ANVIL_TLS_CERT_B64"].encode()).hexdigest(),
            "key_hash":sha256(tls["ANVIL_TLS_KEY_B64"].encode()).hexdigest()}
    body={"name":BASE_NAME,"gpu":{"id":s.GPU,"count":1},"cloud":"SECURE","dataCenterIds":[region],
          "image":s.IMAGE,"disk":s.DISK,"mounts":GlobalVolumeConfig(s.GLOBAL).mounts(),"ports":["8787/tcp"],
          "entrypoint":["python","-u"],"cmd":["-c",GATEWAY.read_text()],
          "env":{**tls,"ANVIL_LIVE_ACTIVATION":identity.marker,"ANVIL_RESUME_TOKEN":token,
                 "ANVIL_RESUME_RATE":str(rate),"ANVIL_RESUME_REGION":region,"ANVIL_RESUME_DEADLINE":work.isoformat()}}
    validate_intent(intent,identity,ready)
    return intent,body

def request_schema(body,identity):
    # Reuse the reviewed REST v2 schema validation; no provider create here.
    from anvil_ctde_sequential_control import validate_request_schema
    validate_create_mounts(body)
    validate_request_schema(body,identity)

def retain_packet(box,root,packet):
    artifacts=FileSystemArtifactStore(root/"objects")
    ref=artifacts.put_bytes(s.canonical(packet),media_type="application/json").artifact_ref
    box.retain(ref,artifacts)
    if read_verified_json(box,ref)!=packet:
        raise PermissionError("private full worker receipt readback differs")
    return ref

def status_check(row,pod):
    if (set(row)!={"pod_id","manifest_hash","state","stage","recovered","persisted","sealed",
                   "error","returncode","worker_exception","frames"}
            or row["pod_id"]!=pod or row["manifest_hash"]!=s.MANIFEST_HASH
            or row["state"] not in ("ready","running","complete","failed")
            or any(not isinstance(row[name],list) or len(row[name])>len(s.ROLES)
                   or len(set(row[name]))!=len(row[name]) or not set(row[name])<=set(s.ROLES)
                   for name in ("recovered","persisted","sealed"))
            or any(row[name] is not None and not re.fullmatch(pattern,row[name]) for name,pattern in
                   (("stage",r"[a-z0-9_]{1,80}"),("error",r"[A-Za-z_]{1,80}"),
                    ("worker_exception",r"[A-Za-z_]{1,60}:[a-z_]{1,60}")))
            or (row["returncode"] is not None and (type(row["returncode"]) is not int or not -255<=row["returncode"]<=255))
            or not isinstance(row["frames"],list) or len(row["frames"])>12
            or any(not isinstance(frame,str) or not re.fullmatch(r"[A-Za-z0-9_]{1,80}\.py:[0-9]{1,7}:[A-Za-z0-9_<>]{1,80}",frame) for frame in row["frames"])):
        raise PermissionError("worker status differs from admitted session")
    return row

def controller(identity,provider,box,root,*,run_id,clock=s.utc_now,pause=time.sleep,
               watchdog=watchdog_started,admission=live_admission,registry=verify_public_image,
               schema=request_schema,tls_factory=new_session_tls,client_factory=DirectAnvilGatewayClient,
               heartbeat=lambda:current_watchdog_job(require_watch=True)):
    started=clock()
    known=set()
    create_attempted=ack=False
    receipt_ref=summary=rate=intent=None
    failure=None
    stage="source_registry"
    cleanup=False
    try:
        if registry(s.IMAGE)["amd64_manifest_digest"]!=s.AMD64:
            raise PermissionError("registry digest differs")
        stage="watchdog"
        start=watchdog(identity)
        ready=validate_ready(box,identity,start,run_id)
        work,hard=s.worker_deadline(start,clock())
        stage="admission"
        if box.allocation_intent(s.ALLOCATION_REF) is not None or identity.discover(provider):
            raise PermissionError("mission already consumed or Pod exists")
        token=token_hex(32)
        certificate,tls=tls_factory(work)
        # All ephemeral bearer and TLS values stay out of public evidence.
        for value in (token,tls["ANVIL_TLS_KEY_B64"]):
            print("::add-mask::"+value,flush=True)
        # Inventory can change while the provider schema is fetched. Allow a
        # bounded re-selection only here, before any watchdog request, durable
        # allocation consumption or provider create. A changed returned quote
        # or any other error still fails closed.
        excluded=[]
        slot=0
        for attempt in range(4):
            s.worker_deadline(start,clock())
            stage="admission"
            region,rate=(admission(provider,identity,excluded_regions=tuple(excluded))
                         if excluded else admission(provider,identity))
            if region in excluded:
                raise PermissionError("placement selection repeated excluded region")
            stage="request_schema"
            intent,body=make_request(identity,ready,rate,work,clock(),token,tls,region=region)
            schema(body,identity)
            stage="final_admission"
            try:
                rechecked=admission(provider,identity,selected_region=region)
            except PlacementUnavailable:
                excluded.append(region)
                log("ANVIL_RESUME_PRECREATE_RESELECT",{"region":region,"attempt":attempt+1})
                continue
            if rechecked!=(region,rate):
                raise PermissionError("quote changed before allocation")
            if watchdog(identity)!=start:
                raise PermissionError("watchdog identity changed")
            validate_ready(box,identity,start,run_id)
            s.worker_deadline(start,clock())
            if clock()>=s.parse_time(intent["startup_deadline"]):
                raise TimeoutError("startup window already expired")
            stage="watchdog_create_grant"
            try:
                granted_at=await_grant(box,identity,intent,slot=slot,clock=clock,pause=pause)
            except PlacementUnavailable:
                excluded.append(region)
                slot+=1
                log("ANVIL_RESUME_WATCHDOG_RESELECT",{"region":region,"slot":slot-1,"attempt":attempt+1})
                continue
            break
        else:
            raise PlacementUnavailable("bounded placement re-selection exhausted")
        if (clock()-granted_at).total_seconds()>45:
            # Delayed grant readback requires fresh provider and active watchdog
            # observations before touching the one-use allocation journal.
            if admission(provider,identity,selected_region=region)!=(region,rate):
                raise PermissionError("quote changed after delayed grant")
            if watchdog(identity)!=start:
                raise PermissionError("watchdog identity changed after delayed grant")
        validate_ready(box,identity,start,run_id)
        s.worker_deadline(start,clock())
        stage="one_use"
        box.consume_allocation(s.ALLOCATION_REF,intent)
        if box.allocation_intent(s.ALLOCATION_REF)!=intent:
            raise PermissionError("one-use durable readback differs")
        if clock()>=s.parse_time(intent["startup_deadline"]) or message(box,"watchdog-abort") is not None:
            raise TimeoutError("allocation no longer supervised")
        s.worker_deadline(start,clock())
        stage="create"
        create_attempted=True
        # Exactly ONE provider mutation; uncertain acceptance is never retried.
        row=provider._create_pod(body,operation_id=identity.marker,gpu_type_ids=[s.GPU])
        pod=row["id"]
        if not re.fullmatch(r"[A-Za-z0-9]{4,40}",pod):
            raise PermissionError("provider returned invalid Pod ID")
        known.add(pod)
        ack=True
        def read_owned():
            observed=provider.get_pod(pod)
            if not identity.qualified(observed,intent):
                raise PermissionError("allocated Pod differs from authorized scope")
            return observed
        stage="provider_readback"
        read_owned()
        box.publish_message("runtime",{"activation":identity.marker,"plan_ref":s.PLAN_REF,"pod_id":pod})
        stage="startup"
        startup=s.parse_time(intent["startup_deadline"])
        client=client_factory(pod,token,startup,certificate,read_owned)
        while clock()<startup:
            if message(box,"watchdog-abort") is not None:
                raise PermissionError("independent watchdog aborted")
            read_owned()
            try:
                if client.request("/health")=={"status":"ready"}: break
            except (OSError,TimeoutError): pass
            pause(3)
        else: raise TimeoutError("gateway did not start")
        initial=status_check(client.request("/status"),pod)
        if initial["state"]!="ready":
            raise PermissionError("worker executed before controller admission")
        prior_safe(provider,identity,allow_own=True)
        if clock()>=startup or message(box,"watchdog-abort") is not None:
            raise PermissionError("startup admission expired")
        box.publish_message("setup-ready",{"activation":identity.marker,"plan_ref":s.PLAN_REF,
                            "pod_id":pod,"manifest":s.MANIFEST_HASH,"verified_at":clock().isoformat()})
        stage="start"
        read_owned()
        if message(box,"watchdog-abort") is not None: raise PermissionError("watchdog aborted before start")
        if heartbeat()!=start: raise PermissionError("watchdog lost before worker start")
        client.deadline=work
        # At most one authenticated start. A lost response is resolved by
        # subsequent status; a ready worker after uncertainty is not restarted.
        try:
            if client.request("/start",b"{}")!={"accepted":True}:
                raise PermissionError("worker refused start")
        except HTTPError:
            raise
        except (OSError,TimeoutError):
            pass
        stage="monitor"
        last=None
        last_heartbeat=clock()
        while clock()<work:
            if (clock()-last_heartbeat).total_seconds()>=60:
                if heartbeat()!=start: raise PermissionError("independent watchdog lost")
                last_heartbeat=clock()
            if message(box,"watchdog-abort") is not None:
                raise PermissionError("watchdog aborted during training")
            read_owned()
            row=status_check(client.request("/status"),pod)
            if row!=last:
                # The qualified gateway only emits fixed stage/role/return-code
                # metadata. No scope values or full scientific receipt here.
                log("ANVIL_AUTONOMOUS_RESUME_STATUS",row);last=row
            if row["state"]=="failed": raise RuntimeError("actual worker failed")
            if row["state"]=="ready": raise RuntimeError("worker start acceptance unresolved; no retry")
            if row["state"]=="complete":
                if row["returncode"]!=0: raise RuntimeError("worker returned nonzero exit")
                break
            pause(5)
        else: raise TimeoutError("bounded training lease expired")
        stage="receipt"
        packet=client.request("/result")
        plan=s.expected_worker_plan(LAUNCHER,pod,work)
        summary=s.validate_receipt(packet,plan=plan,rate=rate,region=region)
        receipt_ref=retain_packet(box,root,packet)
        log("ANVIL_AUTONOMOUS_RESUME_RESULT",{"receipt_ref":receipt_ref,**summary})
    except Exception as exc:
        failure={"stage":stage,"type":type(exc).__name__}
        log("ANVIL_AUTONOMOUS_RESUME_FAILURE",failure)
    finally:
        try: cleanup=identity.cleanup(provider,known_ids=known,pause=pause)
        except Exception as exc:
            log("ANVIL_AUTONOMOUS_RESUME_CLEANUP_UNVERIFIED",{"type":type(exc).__name__})
        terminal={"schema":"anvil.autonomous-resume-terminal.v1","activation":identity.marker,"plan_ref":s.PLAN_REF,
                  "create_attempted":create_attempted,"create_acknowledged":ack,"known_pod_ids":sorted(known),
                  "elapsed_seconds":(clock()-started).total_seconds(),"rate":str(rate) if rate else None,
                  "receipt_ref":receipt_ref,"summary":summary,"failure":failure,
                  "primary_cleanup_confirmed":cleanup,"scientific_claim":False}
        try: box.publish_message("terminal-request",terminal)
        finally: log("ANVIL_AUTONOMOUS_RESUME_TERMINAL",terminal)
    return terminal

def validate_terminal(row,identity):
    if (row.get("schema")!="anvil.autonomous-resume-terminal.v1"
            or row.get("activation")!=identity.marker or row.get("plan_ref")!=s.PLAN_REF
            or type(row.get("create_attempted")) is not bool or type(row.get("create_acknowledged")) is not bool
            or type(row.get("primary_cleanup_confirmed")) is not bool
            or row.get("scientific_claim") is not False
            or not isinstance(row.get("known_pod_ids"),list) or len(row["known_pod_ids"])>1
            or any(not re.fullmatch(r"[A-Za-z0-9]{4,40}",p) for p in row["known_pod_ids"])
            or row["create_acknowledged"]!=(len(row["known_pod_ids"])==1)
            or (row["create_acknowledged"] and not row["create_attempted"])):
        raise PermissionError("terminal controller receipt differs")
    return row

def watchdog_loop(identity,provider,box,ready,*,clock=s.utc_now,pause=time.sleep,admission=live_admission):
    hard=s.parse_time(ready["hard_deadline"])
    stop=hard-timedelta(seconds=s.CLEANUP)
    known=set()
    terminal=intent=None
    abort=None
    confirmed=False
    receipt_verified=False
    early=False
    granted=None
    next_slot=0
    refused_regions=set()
    def announce_abort(reason):
        nonlocal abort
        if abort is None:
            abort=reason
            try: box.publish_message("watchdog-abort",{"activation":identity.marker,"plan_ref":s.PLAN_REF,"reason":reason})
            except Exception: pass
            log("ANVIL_RESUME_WATCHDOG_ABORT",{"reason":reason})
    # Monitor until the work deadline or a positively reconciled terminal.
    # After uncertain create, never return on a transient empty provider list.
    while clock()<hard:
        try:
            rows=identity._known_live(provider,known)
            latest=box.allocation_intent(s.ALLOCATION_REF)
            if latest is not None:
                intent=validate_intent(latest,identity,ready)
            if rows and (intent is None or len(rows)!=1 or not identity.qualified(rows[0],intent)):
                announce_abort("provider_scope")
            if granted is None and next_slot<4 and abort is None:
                proposed=message(box,f"slot-{next_slot}-grant-request")
                if proposed is not None:
                    candidate=validate_intent(proposed,identity,ready)
                    if (rows or intent is not None or candidate["region"] in refused_regions
                            or clock()>=s.parse_time(candidate["startup_deadline"])
                            or (clock()-s.parse_time(candidate["create_at"])).total_seconds()>300):
                        announce_abort("create_grant_refused")
                    else:
                        try:
                            rechecked=admission(provider,identity,selected_region=candidate["region"])
                        except PlacementUnavailable:
                            # This immutable refusal applies only to this slot.
                            # No Pod and no allocation intent exist. Another
                            # distinct region may be proposed before the deadline.
                            box.publish_message(f"slot-{next_slot}-grant",refusal_record(identity,candidate,clock()))
                            refused_regions.add(candidate["region"])
                            log("ANVIL_RESUME_WATCHDOG_REFUSED_REGION",{"region":candidate["region"],"slot":next_slot})
                            next_slot+=1
                        else:
                            if rechecked!=(candidate["region"],Decimal(candidate["rate"])):
                                raise PermissionError("watchdog placement or quote differs")
                            granted=grant_record(identity,candidate,clock())
                            box.publish_message(f"slot-{next_slot}-grant",granted)
            if intent is not None and (granted is None or granted["intent_ref"]!=s.digest(intent)):
                announce_abort("ungranted_allocation")
            latest=message(box,"terminal-request")
            if latest is not None:
                terminal=validate_terminal(latest,identity)
                known.update(terminal["known_pod_ids"])
                if terminal["create_attempted"] and intent is None:
                    announce_abort("create_without_intent")
            if intent is not None:
                setup=message(box,"setup-ready")
                if setup is not None:
                    if (setup.get("activation")!=identity.marker or setup.get("plan_ref")!=s.PLAN_REF
                            or setup.get("pod_id") not in known or setup.get("manifest")!=s.MANIFEST_HASH
                            or not s.parse_time(intent["create_at"])<=s.parse_time(setup["verified_at"])<s.parse_time(intent["startup_deadline"])):
                        announce_abort("invalid_startup_receipt")
                elif clock()>=s.parse_time(intent["startup_deadline"]): announce_abort("startup_timeout")
            if clock()>=stop: announce_abort("work_deadline")
            if abort is not None or terminal is not None:
                # Independently GET every known ID and discover by exact
                # operation markers. Never delete an unrelated resource.
                confirmed=identity.cleanup(provider,known_ids=known,pause=pause)
                if terminal and confirmed:
                    if not terminal["create_attempted"] or terminal["create_acknowledged"]:
                        early=True
                        break
                    # Ambiguous/lost CREATE acknowledgement: continue through
                    # hard lease even if cleanup currently finds nothing.
        except Exception as exc:
            announce_abort(type(exc).__name__)
            try: confirmed=identity.cleanup(provider,known_ids=known,pause=pause)
            except Exception: confirmed=False
        pause(min(5,max(0,(hard-clock()).total_seconds())))
    # Final independent authenticated readback, not a local exit indicator.
    try: confirmed=identity.cleanup(provider,known_ids=known,pause=pause)
    except Exception: confirmed=False
    if terminal and terminal.get("receipt_ref") and confirmed and intent and abort is None:
        try:
            packet=read_verified_json(box,terminal["receipt_ref"])
            pod=terminal["known_pod_ids"][0]
            plan=s.expected_worker_plan(LAUNCHER,pod,s.parse_time(intent["deadline"]))
            summary=s.validate_receipt(packet,plan=plan,rate=Decimal(intent["rate"]),region=intent["region"])
            if summary!=terminal["summary"] or terminal["failure"] is not None:
                raise PermissionError("independent receipt result differs")
            receipt_verified=True
        except Exception as exc:
            announce_abort("receipt_"+type(exc).__name__)
    report={"schema":"anvil.autonomous-resume-review.v1","activation":identity.marker,"plan_ref":s.PLAN_REF,
            "known_pod_ids":sorted(known),"independent_cleanup_confirmed":confirmed,
            "terminal_observed":terminal is not None,"abort":abort,"early_reconciled":early,
            "receipt_hash_and_contract_verified":receipt_verified,"scientific_claim":False,
            "receipt_ref":terminal.get("receipt_ref") if terminal else None}
    box.publish_message("terminal-review",report)
    log("ANVIL_AUTONOMOUS_RESUME_REVIEW",report)
    return report

def main():
    mode=sys.argv[1]
    if mode not in ("controller","prime","watch"): raise ValueError("unexpected operation")
    doc=json.loads((ROOT/s.APPROVAL).read_bytes())
    require_qualification(doc)  # all CLI paths fenced before provider use
    identity=ResumeIdentity(os.environ["GITHUB_SHA"])
    run_id=os.environ["GITHUB_RUN_ID"]
    with tempfile.TemporaryDirectory(prefix="anvil-resume-"+mode+"-") as root:
        provider,box=bind_services(identity.marker,Path(root))
        if mode=="prime":
            prior_safe(provider,identity)
            if identity.discover(provider) or box.allocation_intent(s.ALLOCATION_REF) is not None:
                raise PermissionError("already allocated or consumed")
            start=current_watchdog_job()
            s.worker_deadline(start,s.utc_now())
            box.publish_message("ready",ready_record(identity,start,run_id))
            print("ANVIL_RESUME_WATCHDOG_PRIMED=true",flush=True)
            return
        if mode=="controller":
            terminal=controller(identity,provider,box,Path(root),run_id=run_id)
            if terminal["failure"] is not None or not terminal["primary_cleanup_confirmed"] or not terminal["receipt_ref"]:
                raise SystemExit(1)
        else:
            start=current_watchdog_job()
            ready=validate_ready(box,identity,start,run_id)
            review=watchdog_loop(identity,provider,box,ready)
            if not (review["independent_cleanup_confirmed"] and review["receipt_hash_and_contract_verified"]):
                raise SystemExit(1)

if __name__=="__main__":
    try: main()
    except Exception as exc:
        log("ANVIL_AUTONOMOUS_RESUME_FATAL",{"type":type(exc).__name__})
        raise SystemExit(1) from None

