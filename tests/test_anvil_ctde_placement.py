from decimal import Decimal
from types import SimpleNamespace
from urllib.parse import urlparse,parse_qs,unquote
from copy import deepcopy
import pytest
from hephaestus.providers.runpod.anvil_ctde_placement import discover,select,recheck
from hephaestus.providers.runpod.anvil_ctde_lease import hardware_policy,CTDEPodIdentity,GPU_COUNT,DISK_GB
from hephaestus.providers.runpod.anvil_live_lease import GLOBAL,IMAGE
from hephaestus.providers.runpod.global_volume import GlobalVolumeConfig

class Pricing:
    def __init__(self):
        self.rows={
            "NVIDIA A40":("NONE",None,.59,48),
            "NVIDIA RTX A6000":("MEDIUM","EU-SE-1",.45,48),
            "NVIDIA L40":("HIGH","CA-MTL-1",.60,48),
            "NVIDIA L40S":("HIGH","EU-SE-1",.8,48),
            "NVIDIA A100 80GB PCIe":("LOW","CA-MTL-1",.60,80),
            "NVIDIA A100-SXM4-80GB":("HIGH","EU-SE-1",1.20,80),
            "NVIDIA RTX 6000 Ada Generation":("HIGH","EU-SE-1",.50,24)}
        self.balance=Decimal("10")
        self.autopay=False
        self.calls=[]
    def _request(self,url,method,body):
        self.calls.append((url,method,body))
        assert method=="GET" and body is None
        parsed=urlparse(url)
        if parsed.path.startswith("/v2/global-volumes/"):return {"id":GLOBAL}
        assert parse_qs(parsed.query)=={"include":["AVAILABILITY"],"product":["POD"],"cloud":["SECURE"],"count":[str(GPU_COUNT)]}
        sku=unquote(parsed.path.split("/")[-1])
        stock,region,_,_=self.rows[sku]
        return {"id":sku,"availability":stock,"dataCenters":[{"id":region,"availability":stock}] if region else None}
    def quote_gpu(self,*,gpu_id,datacenter_id,cloud):
        _,_,price,mem=self.rows[gpu_id]
        return SimpleNamespace(gpu_id=gpu_id,datacenter_id=datacenter_id,cloud=cloud,
            price_usd_per_hour=Decimal(str(price)),gpu_memory_gb=mem)
    def account(self):
        return SimpleNamespace(credit_balance_usd=self.balance,already_spending_usd_per_hour=Decimal(".1"),autopay_enabled=self.autopay)

def test_discovery_uses_exact_pairs_and_selects_compatible_alternative():
    p=Pricing()
    result=discover(p,policy=hardware_policy())
    assert result["allocation_attempted"] is False
    assert len(result["inventory"])==len(hardware_policy()["allowed_skus"])
    assert [r["sku"] for r in result["eligible"]]==["NVIDIA L40","NVIDIA RTX A6000","NVIDIA A100 80GB PCIe"]
    assert result["eligible"][0]["maximum_rate"]=="1.22"
    assert all(method=="GET" for _,method,_ in p.calls)
    assert select(p,policy=hardware_policy())==result["eligible"][0]

def test_recheck_refuses_lost_stock_increased_quote_and_unfunded():
    p=Pricing();policy=hardware_policy()
    chosen=select(p,policy=policy)
    assert recheck(p,chosen,policy=policy)==chosen
    sku=chosen["sku"]
    p.rows[sku]=("NONE",None,.6,48)
    with pytest.raises(RuntimeError,match="capacity lost"):recheck(p,chosen,policy=policy)
    p.rows[sku]=("HIGH","CA-MTL-1",.61,48)
    with pytest.raises(PermissionError):recheck(p,chosen,policy=policy)
    p.rows[sku]=("HIGH","CA-MTL-1",.6,48)
    p.balance=Decimal(".1")
    with pytest.raises(PermissionError):recheck(p,chosen,policy=policy)
    with pytest.raises(RuntimeError,match="no fundable"):select(p,policy=policy)

def test_no_arbitrary_policy_or_autopay_and_malformed_inventory_fails_closed():
    p=Pricing();policy=hardware_policy();bad=deepcopy(policy);bad["allowed_skus"].append("unknown")
    with pytest.raises(PermissionError):select(p,policy=bad)
    p.autopay=True
    with pytest.raises(PermissionError):select(p,policy=policy)
    p.autopay=False
    del p.rows["NVIDIA L40"]
    result=discover(p,policy=policy)
    assert next(r for r in result["inventory"] if r["sku"]=="NVIDIA L40")["status"]=="unverified"
    assert result["eligible"][0]["sku"]=="NVIDIA RTX A6000"

def test_selected_alternative_pod_identity_remains_exact():
    identity=CTDEPodIdentity("a"*40)
    sku="NVIDIA L40"
    pod={"name":identity.name,"id":"actualpod123","env":{"ANVIL_LIVE_ACTIVATION":identity.marker,
        "HEPHAESTUS_OPERATION_ID":identity.operation_id,"HEPHAESTUS_REQUEST_SHA256":"b"*64},
        "cloud":"SECURE","gpu":{"id":sku,"count":GPU_COUNT},"image":IMAGE,
        "mounts":GlobalVolumeConfig(GLOBAL).mounts(),"dataCenterId":"CA-MTL-1","disk":DISK_GB,"costPerHr":1.20}
    args=dict(region="CA-MTL-1",sku=sku,maximum_rate=Decimal("1.22"))
    assert identity.qualified(pod,**args)
    assert not identity.qualified(dict(pod,gpu={"id":"NVIDIA L40S","count":GPU_COUNT}),**args)
    assert not identity.qualified(dict(pod,gpu={"id":sku,"count":1}),**args)
    assert not identity.qualified(dict(pod,costPerHr=1.21),**args)


def test_catalog_eur_region_and_expensive_available_pair():
    p=Pricing()
    p.rows["NVIDIA A100-SXM4-80GB"]=("LOW","EUR-IS-1",2.19,80)
    result=discover(p,policy=hardware_policy())
    observed=next(r for r in result["inventory"] if r["sku"]=="NVIDIA A100-SXM4-80GB")
    assert observed["status"]=="observed"
    assert observed["placements"]==[{"region":"EUR-IS-1","stock":"LOW",
        "sku":"NVIDIA A100-SXM4-80GB","maximum_rate":"4.40",
        "vram_per_gpu_gb":80,"eligible":False}]
    assert all(r["sku"]!="NVIDIA A100-SXM4-80GB" for r in result["eligible"])


def test_approved_a100_campaign_has_separate_ceiling_and_exact_scope():
    p=Pricing()
    p.rows["NVIDIA A100-SXM4-80GB"]=("LOW","EUR-IS-1",2.19,80)
    policy=hardware_policy()
    scope=("NVIDIA A100-SXM4-80GB",)
    budget=Decimal("4.50")
    result=discover(p,policy=policy,budget=budget,sku_scope=scope)
    assert len(result["inventory"])==1
    chosen=select(p,policy=policy,budget=budget,sku_scope=scope)
    assert chosen["sku"]==scope[0] and chosen["maximum_rate"]=="4.40"
    assert recheck(p,chosen,policy=policy,budget=budget,sku_scope=scope)==chosen
    for invalid in (None,("NVIDIA L40",)):
        with pytest.raises(PermissionError):discover(p,policy=policy,budget=budget,sku_scope=invalid)
    with pytest.raises(PermissionError):discover(p,policy=policy,budget=Decimal("5"),sku_scope=scope)
    with pytest.raises(PermissionError):recheck(p,chosen,policy=policy,budget=Decimal("1.30"))
    p.balance=Decimal("4.49")
    with pytest.raises(PermissionError):recheck(p,chosen,policy=policy,budget=budget,sku_scope=scope)
