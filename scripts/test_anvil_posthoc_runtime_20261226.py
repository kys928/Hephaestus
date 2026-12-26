"""Capability-only CPU contracts. Never allocate or load a model."""
import base64,io,json,threading
from datetime import datetime,timezone,timedelta
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import anvil_posthoc_eval_admission_20261226 as a
import anvil_posthoc_eval_controller_20261226 as controller
import anvil_posthoc_eval_gateway_20261226 as gw
import anvil_posthoc_eval_entry_20261226 as entry
import anvil_posthoc_eval_live_20261226 as live_entry
from anvil_posthoc_eval_provider_20261226 import EvalIdentity,BoundProvider,request,IMAGE,validate_request_schema
def fails(fn):
    try:fn()
    except (PermissionError,ValueError):return
    raise AssertionError("invalid scope accepted")
now=datetime.now(timezone.utc)
scope={"plan_ref":a.PLAN_REF,"global_volume":a.GLOBAL,"gpu":a.SKU,"region":"EU-RO-1","capability_only":True,"training":False,"promotion":False,"max_allocations":1,
    "start":now.isoformat(),"hard_deadline":(now+timedelta(minutes=10)).isoformat(),"work_deadline":(now+timedelta(minutes=6)).isoformat(),"controller_run_id":"controller","operation_id":"only-owned"}
watch={"scope_ref":a.ref(scope),"independent":True,"state":"armed","run_id":"watchdog"}
live={"region":"EU-RO-1","no_global_mounts":True,"total_hourly_rate_usd":"2.70","balance_usd":"5.00","storage_liability_usd":"1.00","existing_owned_pods":[],"allocation_consumed":False}
assert a.Decimal(a.validate_admission(scope,now=now,watchdog=watch,live=live)["max_cost_usd"])<=a.Decimal("0.47")
fails(lambda:a.validate_admission(scope,now=now,watchdog={**watch,"independent":False},live=live))
fails(lambda:a.validate_admission(scope,now=now,watchdog=watch,live={**live,"balance_usd":"1.05"}))
fails(lambda:a.validate_admission(scope,now=now,watchdog=watch,live={**live,"allocation_consumed":True}))
class Broker:
    def __init__(self):self.terminal=None;self.consumed=False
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
p.owned=["late-visible"];ticks=iter([now,now+timedelta(minutes=10)]);review=controller.run_watchdog(scope,broker=b,provider=p,clock=lambda:next(ticks))
assert review["independent_cleanup_confirmed"] and review["known_ids"]==["late-visible"]
p=Provider();p.live={**live,"balance_usd":"0.00"};b=Broker();term=controller.run_controller(scope,broker=b,provider=p,transport=None,clock=lambda:now)
assert not term["create_attempted"] and p.creates==0
files={n:"fixture" for n in gw.BUNDLE_FILES};raw=json.dumps(files).encode()
assert len(files)==2 and gw.bundle_from_env({"ANVIL_EVAL_BUNDLE":base64.b64encode(raw).decode()},sha256(raw).hexdigest())==files
fails(lambda:gw.bundle_from_env({"ANVIL_EVAL_BUNDLE":base64.b64encode(raw).decode()},"wrong"))
assert "ANVIL_EVAL_TOKEN" not in gw.child_env({"ANVIL_EVAL_TOKEN":"secret","RUNPOD_API_KEY":"secret"})
diag={"step":"cuda_device_count","exception":"PermissionError","errno":13,"path":"/dev/nvidia-uvm","observed":{"logical_devices":0},"hints":["permission denied","nvidia-uvm"]}
receipt={"schema":"anvil.cuda-guard-factorial.v1","purpose":"same_sku_guard_layer_isolation","global_mounted":False,"model_loaded":False,"inference_executed":False,"training_executed":False,"global_write_attempted":False,"trace_status":"not_installed","trace":{"records":[],"truncated":False},"arms":[{"arm":m,"status":"failed","guard":None,"device":None,"scalar_probe":False,"diagnostic":diag,"driver":{"call":"cuInit","code":999,"name":"CUDA_ERROR_UNKNOWN","errno":None,"exception":None},"device_nodes":[],"trace":{"records":[],"truncated":False}} for m in ("native","common","landlock_only","seccomp_only","full")]}

assert controller.verify_capability(receipt)
fails(lambda:controller.verify_capability({**receipt,"model_loaded":True}))
fails(lambda:controller.verify_capability({**receipt,"global_mounted":True}))
fails(lambda:a.validate_admission({**scope,"global_volume":"forbidden"},now=now,watchdog=watch,live=live))
fails(lambda:a.validate_admission(scope,now=now,watchdog=watch,live={**live,"no_global_mounts":False}))
fails(lambda:a.validate_admission(scope,now=now,watchdog=watch,live={**live,"total_hourly_rate_usd":"2.81"}))

identity=EvalIdentity("a"*40)
request_body=request(scope,identity,"a"*64,{"ANVIL_TLS_CERT_B64":"fixture","ANVIL_TLS_KEY_B64":"fixture"})
assert request_body["gpu"]=={"id":a.SKU,"count":1} and request_body["image"]==IMAGE
assert request_body["dataCenterIds"]==["EU-RO-1"] and "mounts" not in request_body
validate_request_schema(request_body,identity)
class IntentBox:
    def allocation_intent(self,ref):return {"fixture":"consumed"}
class ProviderFixture:
    def _create_pod(self,body,*,operation_id,gpu_type_ids):
        from hephaestus.storage.verified import canonical_bytes
        assert operation_id==identity.marker
        key=sha256(canonical_bytes(["https://api.runpod.io/v2","cviwpryzao",operation_id])).hexdigest()
        assert key==identity.operation_id and body["name"]+"-"+key[:32]==identity.name
        return {"id":"fixture-pod"}
binding=BoundProvider(ProviderFixture(),identity,None,IntentBox());binding.body=request_body
assert binding.create_once({**scope,"allocation_ref":"fixture"},{})=="fixture-pod"
assert not (live_entry.ROOT/live_entry.APPROVAL).exists() and not (live_entry.ROOT/live_entry.WORKFLOW).exists()
print("CAPABILITY_PLAN_REF="+a.PLAN_REF+" ALLOCATION_REF="+live_entry.ALLOC)
print("PASS: minimal capability receipt, no Global mounts, exact ownership, cost and independent cleanup gates; zero provider creates")
