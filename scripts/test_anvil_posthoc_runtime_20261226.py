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
       "start":now.isoformat(),"hard_deadline":(now+timedelta(minutes=90)).isoformat(),
       "work_deadline":(now+timedelta(minutes=87)).isoformat(),"controller_run_id":"controller"}
watch={"scope_ref":a.ref(scope),"independent":True,"state":"armed","run_id":"watchdog"}
live={"region":"EUR-IS-1","global_available":True,"total_hourly_rate_usd":"2.80","balance_usd":"9.00","storage_liability_usd":"1.00","existing_owned_pods":[],"allocation_consumed":False}
assert a.Decimal(a.validate_admission(scope,now=now,watchdog=watch,live=live)["max_cost_usd"])==a.Decimal("4.20")
fails(lambda:a.validate_admission(scope,now=now,watchdog={**watch,"independent":False},live=live))
fails(lambda:a.validate_admission(scope,now=now,watchdog=watch,live={**live,"balance_usd":"4.50"}))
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

import io,threading
class FailedProcess:
    stdout=io.BytesIO(b"unshare: unshare failed: Operation not permitted\nsecret raw output not retained\n")
    def wait(self,timeout):return 1
    def poll(self):return 1
g=gw.Gateway.__new__(gw.Gateway)
g.root=Path("/fixture");g.scripts=Path("/fixture");g.deadline=now+timedelta(minutes=1)
g.popen=lambda *a,**k:FailedProcess();g.lock=threading.Lock();g.state="running";g.rows=[];g.failure=None;g.result=None;g.stage="gateway_ready"
g._run()
assert g.state=="failed" and g.failure=="mount_namespace_permission_denied" and g.stage=="gateway_ready"
assert "secret raw" not in json.dumps(g.status())
print("PASS: fail-closed mount denial and redacted worker diagnostics remain attributable")
