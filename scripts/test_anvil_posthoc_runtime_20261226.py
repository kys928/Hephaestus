"""CPU-only verifier; no actor model or provider calls."""
from pathlib import Path
from tempfile import TemporaryDirectory
from datetime import datetime, timezone, timedelta
from hashlib import sha256
import json
from hephaestus.schemas.anvil_ctde import digest
from hephaestus.training.anvil_ctde_checkpoint import checkpoint_inventory
import anvil_posthoc_eval_worker_20261226 as w
import anvil_posthoc_eval_admission_20261226 as a

def fails(fn):
    try:fn()
    except (PermissionError,ValueError):return
    raise AssertionError("invalid scope accepted")

with TemporaryDirectory() as root:
    src=Path(root)/"source";dest=Path(root)/"dest";src.mkdir();dest.mkdir()
    contents={"model/config.json":b'{}',"model/model.safetensors":b'fixture only',"optimizer.bin":b"not used"}
    manifests={}
    for role in w.ROLES:
        doc={"role":role,"files":{k:{"bytes":len(v),"sha256":sha256(v).hexdigest()} for k,v in contents.items()}}
        ref=digest(doc);manifests[role]=ref
        p=src/("policy-"+ref[7:]);p.mkdir()
        (p/"manifest.json").write_text(json.dumps(doc))
        for k,v in contents.items():
            f=p/k;f.parent.mkdir(exist_ok=True);f.write_bytes(v)
    original=w.TRAINED;w.TRAINED=manifests
    verifier,receipt=w.stage_trained(src,dest,datetime.now(timezone.utc)+timedelta(seconds=30))
    for role,ref in manifests.items():
        p=dest/("policy-"+ref[7:]);assert verifier(p)["role"]==role
        assert not (p/"optimizer.bin").exists()
        assert checkpoint_inventory(src/p.name)["role"]==role
    w.TRAINED=original
now=datetime.now(timezone.utc)
scope={"plan_ref":a.PLAN_REF,"global_volume":a.GLOBAL,"gpu":a.SKU,"region":"EUR-IS-1","training":False,"promotion":False,"max_allocations":1,
       "start":now.isoformat(),"hard_deadline":(now+timedelta(minutes=60)).isoformat(),
       "work_deadline":(now+timedelta(minutes=54)).isoformat(),"controller_run_id":"controller"}
watch={"scope_ref":a.ref(scope),"independent":True,"state":"armed","run_id":"watchdog"}
live={"region":"EUR-IS-1","global_available":True,"total_hourly_rate_usd":"2.80","balance_usd":"9.00","storage_liability_usd":"1.00","existing_owned_pods":[],"allocation_consumed":False}
assert a.Decimal(a.validate_admission(scope,now=now,watchdog=watch,live=live)["max_cost_usd"])==a.Decimal("2.80")
fails(lambda:a.validate_admission(scope,now=now,watchdog={**watch,"independent":False},live=live))
fails(lambda:a.validate_admission(scope,now=now,watchdog=watch,live={**live,"balance_usd":"3.60"}))
fails(lambda:a.validate_admission(scope,now=now,watchdog=watch,live={**live,"allocation_consumed":True}))
assert a.admit_teardown(["pod"],{"pod":{"status":"absent","operation_id":"op"}},discovery_empty=True,operation_id="op")
fails(lambda:a.admit_teardown(["pod"],{},discovery_empty=True,operation_id="op"))
print("PASS: verified model-only staging (all 5), cost/lease/teardown contract")

import anvil_posthoc_eval_gateway_20261226 as gw
import base64
files={n:"fixture" for n in gw.BUNDLE_FILES}
raw=json.dumps(files).encode()
assert gw.bundle_from_env({"ANVIL_EVAL_BUNDLE":base64.b64encode(raw).decode()},sha256(raw).hexdigest())==files
fails(lambda:gw.bundle_from_env({"ANVIL_EVAL_BUNDLE":base64.b64encode(raw).decode()},"wrong"))
assert "ANVIL_EVAL_TOKEN" not in gw.child_env({"ANVIL_EVAL_TOKEN":"secret","RUNPOD_API_KEY":"secret"})
command=gw.mount_command(Path("/safe/entry.py"),Path("/safe/root"),now+timedelta(minutes=1))
assert command[:4]==["unshare","--mount","--propagation","private"] and "remount,bind,ro" in command[6]
print("PASS: bundle digest, credential isolation and fail-closed read-only mount command (mock; not live mount)")

import anvil_posthoc_eval_controller_20261226 as controller
scope["operation_id"]="only-owned"
watch["scope_ref"]=a.ref(scope)
class Broker:
    def __init__(self):self.terminal=None;self.review=None;self.consumed=False
    def watchdog_grant(self,s):return watch
    def consume_once(self,s,ad):
        if self.consumed:return False
        self.consumed=True;return True
    def watchdog_still_active(self,s):return True
    def publish_terminal(self,row):self.terminal=row
    def publish_independent_grant(self,s):pass
    def read_terminal(self,s):return self.terminal
    def abort_requested(self,s):return False
    def publish_review(self,r):self.review=r
    def wait_bounded(self):pass
class Provider:
    def __init__(self):self.creates=0;self.cleanups=[];self.owned=[];self.live=live
    def readonly_admission(self,s):return self.live
    def create_once(self,s,ad):self.creates+=1;self.owned=["lost"];raise TimeoutError("ambiguous create")
    def cleanup_exact(self,op,ids):
        assert op=="only-owned";self.cleanups.append(ids);self.owned=[]
    def discover_exact(self,op):return self.owned
    def independent_readback(self,op,ids):return {x:{"status":"absent","operation_id":op} for x in ids}
b=Broker();p=Provider();term=controller.run_controller(scope,broker=b,provider=p,transport=None,clock=lambda:now)
assert term["create_attempted"] and p.creates==1 and p.cleanups and not term["start_attempted"]
# Independent watchdog sees an ambiguously accepted owned Pod and removes it.
p.owned=["late-visible"];ticks=iter([now,now+timedelta(minutes=90)]);review=controller.run_watchdog(scope,broker=b,provider=p,clock=lambda:next(ticks))
assert review["independent_cleanup_confirmed"] and review["known_ids"]==["late-visible"]
p=Provider();p.live={**live,"balance_usd":"0.00"};b=Broker()
term=controller.run_controller(scope,broker=b,provider=p,transport=None,clock=lambda:now)
assert not term["create_attempted"] and p.creates==0

from hephaestus.providers.runpod.execution import AmbiguousRunPodOperation,RunPodApiError,RunPodExecutionAdapter
from hephaestus.providers.runpod.rejection_diagnostics import RejectionDiagnostic,classify_error_bytes
from hephaestus.providers.runpod.config import RunPodConfig
secret="fixture-token-do-not-retain"
rejection=classify_error_bytes(json.dumps({"error":"invalid GPU, insufficient capacity; api_key="+secret,"request":{"secret":secret}}).encode())
class AmbiguousProvider(Provider):
    def create_once(self,s,ad):
        self.creates+=1
        raise AmbiguousRunPodOperation("raw response "+secret,status_code=400,rejection=rejection)
class LateBroker(Broker):
    def __init__(self,p):super().__init__();self.p=p;self.waits=0
    def wait_bounded(self):
        self.waits+=1
        if self.waits==1:self.p.owned=["delayed-exact-owned"]
p=AmbiguousProvider();b=LateBroker(p)
term=controller.run_controller(scope,broker=b,provider=p,transport=None,clock=lambda:now)
diag=term["provider_diagnostic"]
assert diag["http_status"]==400 and diag["rejection"]["authoritative"] is False
assert set(diag["rejection"]["hints"])=={"validation_hint","capacity_hint"} and diag["rejection"]["fields"]==["gpu"]
assert diag["disposition"]=="create_acceptance_unknown" and diag["late_create_watchdog_required"] and not diag["retry_authorized"] and not diag["authoritative"]
assert term["failure_stage"]=="create_once" and term["known_ids"]==[] and not term["start_attempted"] and p.creates==1
assert secret not in json.dumps(term) and "raw response" not in json.dumps(term)
# A 400 hint never shortens the late-create surveillance. Start with no owned
# resource, inject a delayed appearance only on the next bounded watchdog poll.
ticks=iter([now,now+timedelta(minutes=1),now+timedelta(minutes=90)])
review=controller.run_watchdog(scope,broker=b,provider=p,clock=lambda:next(ticks))
assert b.waits==2 and review["known_ids"]==["delayed-exact-owned"] and review["independent_cleanup_confirmed"] and p.creates==1
assert ["delayed-exact-owned"] in p.cleanups
# Malformed/custom rejection data must never be serialized.
class Untrusted:
    def as_dict(self):return {"secret":secret}
unsafe=controller.provider_failure_receipt(AmbiguousRunPodOperation(secret,status_code=999,rejection=Untrusted()),"create_once",create_attempted=True,known_ids=[],start_attempted=False)
assert unsafe["http_status"] is None and unsafe["rejection"] is None and secret not in json.dumps(unsafe)
direct=controller.provider_failure_receipt(RunPodApiError(secret,status_code=503),"live_admission",create_attempted=False,known_ids=[],start_attempted=False)
assert direct["http_status"]==503 and direct["disposition"]=="provider_error" and not direct["late_create_watchdog_required"]
assert controller.provider_failure_receipt(RuntimeError(secret),"worker_poll",create_attempted=True,known_ids=["p"],start_attempted=True) is None
# Actual SDK _create_pod wrapper propagates bounded response fields and a
# repeated call can only reconcile GET; no further POST on the same intent.
class FakeSecrets:
    def resolve(self,ref):return secret
class FakeTransport:
    def __init__(self):self.methods=[]
    def request(self,method,url,*,headers,json_body=None):
        self.methods.append(method)
        if method=="POST":raise RunPodApiError(secret,status_code=400,rejection=rejection)
        assert method=="GET"
        return 200,{"pods":[],"pagination":{"hasNextPage":False}}
with TemporaryDirectory() as work:
    t=FakeTransport();sdk=RunPodExecutionAdapter(RunPodConfig("EU-RO-1","fixture-volume","https://fixture.invalid","https://api.runpod.io/v2"),FakeSecrets(),transport=t,state_root=Path(work))
    try:sdk._create_pod({"name":"fixture-guard","gpu":{"id":"fixture","count":1}},operation_id="fixture")
    except AmbiguousRunPodOperation as exc:
        got=controller.provider_failure_receipt(exc,"create_once",create_attempted=True,known_ids=[],start_attempted=False)
        assert got["http_status"]==400 and got["rejection"]==rejection.as_dict() and secret not in json.dumps(got)
    else:raise AssertionError("ambiguous create was accepted")
    try:sdk._create_pod({"name":"fixture-guard","gpu":{"id":"fixture","count":1}},operation_id="fixture")
    except AmbiguousRunPodOperation:pass
    else:raise AssertionError("ambiguous reconciliation accepted")
    assert t.methods==["POST","GET"],t.methods
print("PASS: actual SDK ambiguous POST status/rejection custody, no secret leakage, one create, delayed owned Pod independently removed at hard lease")
print("PASS: lost provider ACK no retry, fail-closed funding, independent exact-operation teardown")

from anvil_posthoc_eval_provider_20261226 import EvalIdentity,request,material,IMAGE,validate_request_schema
identity=EvalIdentity("a"*40)
request_body=request(scope,identity,"a"*64,{"ANVIL_TLS_CERT_B64":"fixture","ANVIL_TLS_KEY_B64":"fixture"})
assert request_body["gpu"]=={"id":a.SKU,"count":1} and request_body["image"]==IMAGE
assert request_body["dataCenterIds"]==["EUR-IS-1"] and request_body["mounts"]=={"global":[{"volumeId":a.GLOBAL,"path":"/workspace-global"}]}
validate_request_schema(request_body,identity)
import anvil_posthoc_eval_live_20261226 as live_entry
assert not (live_entry.ROOT/live_entry.APPROVAL).exists() and not (live_entry.ROOT/live_entry.WORKFLOW).exists()
print("PASS: live public REST request schema, inactive activation, no provider mutation")

from anvil_posthoc_eval_provider_20261226 import BoundProvider
class IntentBox:
    def allocation_intent(self,ref):return {"fixture":"consumed"}
class ProviderFixture:
    def _create_pod(self,body,*,operation_id,gpu_type_ids):
        assert operation_id==identity.marker # SDK hashes marker, not operation digest
        from hephaestus.storage.verified import canonical_bytes
        key=sha256(canonical_bytes(["https://api.runpod.io/v2","cviwpryzao",operation_id])).hexdigest()
        assert key==identity.operation_id
        assert body["name"]+"-"+key[:32]==identity.name
        return {"id":"fixture-pod"}
binding=BoundProvider(ProviderFixture(),identity,None,IntentBox());binding.body=request_body
assert binding.create_once({**scope,"allocation_ref":"fixture"},{})=="fixture-pod"
print("PASS: existing SDK ownership hash and exact provider name binding")

# No real model load: exact archive source and staged local custody fixture.
import io
from types import SimpleNamespace
import anvil_posthoc_split_worker_20261226 as split
with TemporaryDirectory() as root:
    root=Path(root);archives=root/"archives";archives.mkdir()
    specs={r:SimpleNamespace(adapter=SimpleNamespace(bytes=12,sha256=sha256(b"adapter test").hexdigest(),s3_key="source/"+r)) for r in split.ROLES}
    stack=SimpleNamespace(resolve=lambda r:specs[r]);receipts={}
    for role in split.ROLES:
        spec=stack.resolve(role);receipts[role]=split.copy_adapter(io.BytesIO(b"adapter test"),archives/(role+".tar.gz"),spec.adapter.bytes,spec.adapter.sha256,datetime.now(timezone.utc)+timedelta(seconds=30))
    source=split.LocalAdapterSource(archives,stack,receipts)
    for role in split.ROLES:
        with source.get_object(Bucket="local-verified-adapters",Key="source/"+role)["Body"] as f:assert f.read()==b"adapter test"
    fails(lambda:source.get_object(Bucket=split.GLOBAL_ID,Key="source/judge"))
    fails(lambda:source.get_object(Bucket="local-verified-adapters",Key="arbitrary"))
    try:split.copy_adapter(io.BytesIO(b"adapter bad"),archives/"bad.tar.gz",12,sha256(b"adapter test").hexdigest(),datetime.now(timezone.utc)+timedelta(seconds=30))
    except (PermissionError,ValueError):pass
    else:raise AssertionError("corrupt adapter admitted")
    weights=root/"weights";weights.mkdir();mapping={}
    for role in split.ROLES:
        content=b"model fixture"
        doc={"role":role,"files":{"model/config.json":{"bytes":len(content),"sha256":sha256(content).hexdigest()},"optimizer.bin":{"bytes":1,"sha256":"unused"}}}
        ref=digest(doc);mapping[role]=ref;p=weights/("policy-"+ref[7:]);(p/"model").mkdir(parents=True)
        (p/"model/config.json").write_bytes(content);(p/"manifest.json").write_text(json.dumps(doc))
    original=split.TRAINED;split.TRAINED=mapping
    verify=split.local_checkpoint_verifier(weights)
    for role,ref in mapping.items():assert verify(weights/("policy-"+ref[7:]))["role"]==role
    split.TRAINED=original
guard={"source_read_only_domain":True,"metadata_blocked":True,"gpu_ioctls_allowed":False}
ig={"proc_task_write_scope":"self_numeric_task_only","proc_task_write_mask":16386,"proc_thread_comm_verified":True,"global_open_read_write_denied":True,"metadata_blocked":True,"gpu_device_count":2,"physical_gpu_nodes":["/dev/nvidia7"]}
packet={"staging":{"guard":guard},"inference_guard":ig,"early_cuda_admission":{"guard":ig,"scalar_probe":True,"model_loaded":False,"device":{"fixture":True}},"inference_device":{"fixture":True},"training_executed":False,"promotion_authorized":False}
packet["inference_handoff"]={"schema":"anvil.inference-handoff.v1","preflight_ref":digest(packet["early_cuda_admission"]),"stage_fixture_ref":digest({"schema":"anvil.inference-handoff-fixture.v1","pre_staging":True,"model_loaded":False}),"typed_paths_verified":True,"env_paths_verified":True,"staged_empty":True,"model_loaded":False}
assert controller.verify_split_guards(packet)
fails(lambda:controller.verify_split_guards({**packet,"inference_handoff":None}))
fails(lambda:controller.verify_split_guards({**packet,"inference_guard":{"global_open_read_write_denied":False}}))
print("PASS: verified local-only original adapters, model-only staged identities and split guard receipt")

import anvil_posthoc_eval_entry_20261226 as entry
with TemporaryDirectory() as root:
    root=Path(root);original_process=entry.process
    def fixture_process(args,deadline,on_line):
        child=Path(args[args.index("--root")+1])
        if "--preflight" in args:
            proof={"schema":"anvil.early-cuda-admission.v1","guard":{"global_open_read_write_denied":True,"proc_task_write_scope":"self_numeric_task_only","proc_task_write_mask":16386,"proc_thread_comm_verified":True},"scalar_probe":True,"model_loaded":False}
            (child/"preflight.json").write_bytes(entry.canonical(proof))
            on_line("ANVIL_EVAL_PREFLIGHT_RECEIPT="+digest(proof))
        elif "--handoff-only" in args:
            return original_process(args,deadline,on_line)
        elif "--stage" in args:
            done={"fixture":"stage"}
            (child/"stage_receipt.json").write_bytes(entry.canonical(done))
            on_line("ANVIL_EVAL_STAGE_RECEIPT="+digest(done))
        else:
            assert "--infer" in args and child==root/"inference"
            assert args[args.index("--staged")+1]==str(root/"staged")
            evidence=child/"evidence";evidence.mkdir()
            for arm in ("original","trained"):
                row={"fixture":arm};packet={"row_ref":digest(row),"row":row};name=packet["row_ref"][7:]+".json"
                (evidence/name).write_bytes(entry.canonical(packet));on_line("ANVIL_EVAL_ROW="+name)
            raw=entry.canonical({"fixture":"paired"})
            (evidence/"result.json").write_bytes(raw);on_line("ANVIL_EVAL_RESULT="+sha256(raw).hexdigest())
    entry.process=fixture_process
    entry.coordinator(root,datetime.now(timezone.utc)+timedelta(minutes=20))
    entry.process=original_process
    assert len(list((root/"evidence").glob("*.json")))==3
    assert json.loads((root/"evidence/result.json").read_bytes())["fixture"]=="paired"
    assert json.loads((root/"evidence/result.json").read_bytes())["inference_handoff"]["typed_paths_verified"] is True
print("PASS: stage and inference separate child handoff, hash-bound row forwarding and complete result custody")
