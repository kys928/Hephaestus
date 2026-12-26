"""Production provider adapter candidate using existing reviewed RunPod SDK paths.
No standalone CLI or activation. All mutations require the qualified controller.
"""
from pathlib import Path
from datetime import datetime,timezone
from decimal import Decimal
from hashlib import sha256
from base64 import b64encode
from secrets import token_hex
from urllib.request import Request
from urllib.error import URLError
import os,json,re,time
from hephaestus.providers.runpod.anvil_live_lease import AnvilPodIdentity
from hephaestus.providers.runpod.anvil_live_transport import DirectAnvilGatewayClient,new_session_tls
from hephaestus.providers.runpod.config import RunPodConfig
from hephaestus.providers.runpod.cost_intelligence import ReadOnlyRunPodPricing,usd
from hephaestus.providers.runpod.execution import RunPodExecutionAdapter,RunPodApiError,validate_create_mounts
from hephaestus.providers.runpod.global_volume import GlobalVolumeConfig
from anvil_ctde_sequential_control import validate_request_schema
from anvil_posthoc_eval_admission_20261226 import GLOBAL,SKU,ref

IMAGE="ghcr.io/kys928/hephaestus-anvil-runtime@sha256:101218d175fe3cd4ce71b6bc47a50708d44172ca899e53caa50dfea18f5a3cba"
AMD64="sha256:73377bf59d41b74a54a56d192f4b27370b613ebb7f369362470fda16559c708f"
DISK=600
SCRIPTS=Path(__file__).resolve().parent
REGIONAL="cviwpryzao"
PREFIX="hephaestus-anvil-self-task-cuda"
class EvalIdentity(AnvilPodIdentity):
    @property
    def name(self):return PREFIX+"-"+self.operation_id[:32]

def material():
    gateway=(SCRIPTS/"anvil_posthoc_eval_gateway_20261226.py").read_text()
    names=("anvil_posthoc_eval_20261226.py","anvil_posthoc_eval_worker_20261226.py","anvil_posthoc_eval_entry_20261226.py","anvil_posthoc_split_worker_20261226.py","anvil_landlock_staging_20261226.py","anvil_landlock_base_stage_20261226.py")
    raw=json.dumps({n:(SCRIPTS/n).read_text() for n in names},sort_keys=True,separators=(",",":")).encode()
    return gateway,raw

def request(scope,identity,token,tls):
    gateway,raw=material()
    if scope["region"]=="EU-CZ-1" or not re.fullmatch(r"[A-Z0-9]{2,8}(?:-[A-Z0-9]{1,12}){1,4}",scope["region"]):
        raise PermissionError("placement invalid")
    return {"name":PREFIX,"gpu":{"id":SKU,"count":1},"cloud":"SECURE","dataCenterIds":[scope["region"]],
      "image":IMAGE,"disk":DISK,"mounts":GlobalVolumeConfig(GLOBAL).mounts(),"ports":["8787/tcp"],
      "entrypoint":["python","-u"],"cmd":["-c",gateway],
      "env":{**tls,"ANVIL_LIVE_ACTIVATION":identity.marker,"ANVIL_EVAL_TOKEN":token,
        "ANVIL_EVAL_REGION":scope["region"],"ANVIL_EVAL_DEADLINE":scope["work_deadline"],
        "ANVIL_EVAL_BUNDLE":b64encode(raw).decode(),"ANVIL_EVAL_BUNDLE_SHA256":sha256(raw).hexdigest()}}

def config():
    return RunPodConfig("EU-CZ-1",REGIONAL,"https://s3api-eu-cz-1.runpod.io","https://api.runpod.io/v2")

class BoundProvider:
    def __init__(self,provider,identity,pricing,box):
        self.provider=provider;self.identity=identity;self.pricing=pricing;self.box=box;self.body=None;self.token=None;self.cert=None
    def readonly_admission(self,scope):
        p=self.pricing;base="https://api.runpod.io/v2";region=scope["region"]
        if region=="EU-CZ-1":raise PermissionError("excluded region")
        global_ok=p._request(base+"/global-volumes/"+GLOBAL,"GET",None).get("id")==GLOBAL
        account=p.account();row=p._request(base+"/catalog/datacenters/"+region+"?include=GPU_AVAILABILITY","GET",None)
        hits=[q for q in row["gpuAvailability"] if q["id"]==SKU and q["availability"] in ("HIGH","MEDIUM","LOW")]
        q=p.quote_gpu(gpu_id=SKU,datacenter_id=region)
        if account.autopay_enabled is not False or row["id"]!=region or len(hits)!=1 or q.gpu_id!=SKU or q.gpu_memory_gb!=96 or q.cloud!="SECURE" or q.datacenter_id!=region:
            raise PermissionError("live quote, stock or funding contract differs")
        if not account.credit_balance_usd.is_finite() or not account.already_spending_usd_per_hour.is_finite() or account.already_spending_usd_per_hour<0:
            raise PermissionError("invalid live funding")
        competitors=[x for x in self.provider.list_pods() if str(x.get("name","")).startswith(("hephaestus-anvil-","hephaestus-anvil-posthoc-"))]
        if competitors:raise PermissionError("competing Anvil Pod exists")
        return {"region":region,"global_available":global_ok,"total_hourly_rate_usd":str(q.price_usd_per_hour+Decimal(".09")),
            "balance_usd":str(account.credit_balance_usd-account.already_spending_usd_per_hour*Decimal("1.0")),
            "storage_liability_usd":"1.00","existing_owned_pods":[],"allocation_consumed":self.box.allocation_intent(scope["allocation_ref"]) is not None}
    def prepare(self,scope):
        from anvil_ctde_registry import verify_public_image
        if verify_public_image(IMAGE)["amd64_manifest_digest"]!=AMD64:raise PermissionError("image identity differs")
        self.token=token_hex(32);self.cert,tls=new_session_tls(datetime.fromisoformat(scope["work_deadline"]))
        for value in (self.token,tls["ANVIL_TLS_KEY_B64"]):print("::add-mask::"+value,flush=True)
        self.body=request(scope,self.identity,self.token,tls)
        validate_create_mounts(self.body);validate_request_schema(self.body,self.identity)
    def create_once(self,scope,admitted):
        if self.body is None or self.box.allocation_intent(scope["allocation_ref"]) is None:
            raise PermissionError("missing exact request or durable allocation")
        row=self.provider._create_pod(self.body,operation_id=self.identity.marker,gpu_type_ids=[SKU])
        return row["id"]
    def verify_owned(self,pod,scope):
        x=self.provider.get_pod(pod);self.identity.owned(x);g=x["gpu"];env=x["env"]
        if x["cloud"]!="SECURE" or x["dataCenterId"]!=scope["region"] or g["id"]!=SKU or g["count"]!=1 or x["image"]!=IMAGE or x["disk"]!=DISK or x["mounts"]!=GlobalVolumeConfig(GLOBAL).mounts():
            raise PermissionError("allocated Pod differs")
        gateway,raw=material()
        if x["entrypoint"]!=["python","-u"] or x["cmd"]!=["-c",gateway] or env.get("ANVIL_EVAL_BUNDLE_SHA256")!=sha256(raw).hexdigest() or env.get("ANVIL_EVAL_BUNDLE")!=b64encode(raw).decode() or env.get("ANVIL_EVAL_REGION")!=scope["region"] or env.get("ANVIL_EVAL_DEADLINE")!=scope["work_deadline"]:
            raise PermissionError("independent gateway source or lease differs")
        if self.body is not None and (x["entrypoint"]!=self.body["entrypoint"] or x["cmd"]!=self.body["cmd"] or any(env.get(k)!=v for k,v in self.body["env"].items())):
            raise PermissionError("allocated worker payload differs")
        if not 0<usd(x.get("costPerHr",x.get("cost")))+Decimal(".09")<=Decimal("2.80"):
            raise PermissionError("allocated rate outside scope")
        return True
    def cleanup_exact(self,operation,ids):
        if operation!=self.identity.operation_id:raise PermissionError("cleanup operation differs")
        return self.identity.cleanup(self.provider,known_ids=ids)
    def discover_exact(self,operation):
        if operation!=self.identity.operation_id:raise PermissionError("discovery operation differs")
        return [self.identity.owned(row) for row in self.identity.discover(self.provider)]
    def independent_readback(self,operation,ids):
        if operation!=self.identity.operation_id:raise PermissionError("readback operation differs")
        result={}
        for pod in ids:
            try:row=self.provider.get_pod(pod)
            except RunPodApiError as e:
                if e.status_code==404:result[pod]={"status":"absent","operation_id":operation};continue
                raise
            self.identity.owned(row)
            result[pod]={"status":"present","operation_id":operation}
        return result

class EvalTransport:
    def __init__(self,bound):self.bound=bound
    def connect(self,pod,scope):
        b=self.bound
        class Client(DirectAnvilGatewayClient):
            def status(self):return self.request("/status")
            def start_once(self):return self.request("/start",b"")
            def artifact(self,name):
                if not re.fullmatch(r"(?:[a-f0-9]{64}|result)\.json",name):raise PermissionError("artifact path differs")
                # Reuse exact ephemeral TLS trust and frozen direct endpoint;
                # only read result body (bounded) with no redirect or retry.
                remaining=(self.deadline-datetime.now(timezone.utc)).total_seconds()
                if remaining<=0:raise TimeoutError("deadline")
                req=Request(self.base+"/artifact/"+name,headers={"Authorization":"Bearer "+self.token})
                with self.opener.open(req,timeout=min(30,remaining)) as response:raw=response.read(32*1024*1024+1)
                if len(raw)>32*1024*1024:raise ValueError("artifact ceiling")
                return json.loads(raw)
        client=Client(pod,b.token,datetime.fromisoformat(scope["work_deadline"]),b.cert,
                      lambda:b.provider.get_pod(pod))
        startup=min(datetime.fromisoformat(scope["work_deadline"]),datetime.now(timezone.utc)+__import__("datetime").timedelta(seconds=300))
        while datetime.now(timezone.utc)<startup:
            try:
                status=client.status()
                if status.get("pod_id")==pod and status.get("state")=="ready":return client
                raise PermissionError("unexpected worker status")
            except (URLError,TimeoutError,OSError):time.sleep(3)
        raise TimeoutError("worker startup")
