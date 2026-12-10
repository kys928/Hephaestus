"""Read-only capability-based CTDE placement. Never provision resources.

The workload still needs two homogeneous GPUs on one physical host. Exact
provider inventory is queried per candidate and count; a catalog maximum
does not guarantee stock. All candidate architectures remain qualification
targets, not certified production hardware.
"""
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from urllib.parse import quote
from hephaestus.providers.runpod.anvil_ctde_lease import (
    GPU_COUNT,GPU_SKU,DISK_ALLOWANCE,LEASE_SECONDS,MAX_COST,
    count_qualified_regions,hardware_policy)
from hephaestus.providers.runpod.anvil_live_lease import GLOBAL,fundable
from hephaestus.providers.runpod.cost_intelligence import usd

BASE="https://api.runpod.io/v2"
STOCK_RANK={"HIGH":0,"MEDIUM":1,"LOW":2}

def validate_policy(policy):
    if policy!=hardware_policy():
        raise PermissionError("hardware capability policy differs")
    return policy

def approved_scope(budget,sku_scope,policy):
    # The historic default stays unchanged. Higher spending is permitted only
    # for the explicitly authorized A100 SXM4 disposable campaign.
    if budget==MAX_COST and sku_scope is None:return policy["allowed_skus"]
    if budget==Decimal("4.50") and sku_scope==("NVIDIA A100-SXM4-80GB",):return list(sku_scope)
    raise PermissionError("unapproved qualification spending scope")


def discover(pricing,*,policy,budget=MAX_COST,sku_scope=None,report=lambda _:None):
    """Discover exact compatible pair inventory and prices, without a POST allocation."""
    validate_policy(policy)
    candidates=approved_scope(budget,sku_scope,policy)
    if pricing._request(BASE+"/global-volumes/"+GLOBAL,"GET",None).get("id")!=GLOBAL:
        raise PermissionError("Global Volume identity differs")
    account=pricing.account()
    if account.autopay_enabled:
        raise PermissionError("prepaid funding required")
    def observe(sku):
        data=pricing._request(BASE+"/catalog/gpus/"+quote(sku,safe="")+
            "?include=AVAILABILITY&product=POD&cloud=SECURE&count="+str(GPU_COUNT),"GET",None)
        regions=count_qualified_regions(data,sku)
        if not regions:
            return {"sku":sku,"status":"no_pair_capacity","placements":[]}
        placements=[]
        for chosen in regions:
            q=pricing.quote_gpu(gpu_id=sku,datacenter_id=chosen["region"],cloud="SECURE")
            if q.gpu_id!=sku or q.datacenter_id!=chosen["region"] or q.cloud!="SECURE":
                raise PermissionError("exact price identity differs")
            if type(q.gpu_memory_gb) is not int or q.gpu_memory_gb<policy["min_nominal_vram_gb"]:
                continue
            rate=GPU_COUNT*usd(q.price_usd_per_hour)+DISK_ALLOWANCE
            if rate<=DISK_ALLOWANCE:
                raise PermissionError("invalid GPU quote")
            placements.append(dict(chosen,sku=sku,maximum_rate=str(rate),
                vram_per_gpu_gb=q.gpu_memory_gb,
                eligible=fundable(account,rate,LEASE_SECONDS,budget=budget)))
        return {"sku":sku,"status":"observed","placements":placements}
    def safe_observe(sku):
        try:return observe(sku)
        except Exception as exc:
            # Unknown or malformed responses never authorize a candidate.
            return {"sku":sku,"status":"unverified","error_type":type(exc).__name__,"placements":[]}
    with ThreadPoolExecutor(max_workers=4) as pool:
        inventory=list(pool.map(safe_observe,candidates))
    eligible=[{k:v for k,v in row.items() if k!="eligible"}
              for candidate in inventory for row in candidate["placements"] if row["eligible"]]
    # Prefer reliable stock, then lower cost, then more memory; deterministic
    # tie-breaks. No unmeasured training-speed or interconnect claims.
    eligible.sort(key=lambda q:(STOCK_RANK[q["stock"]],usd(q["maximum_rate"]),
        -q["vram_per_gpu_gb"],q["region"]!="EU-SE-1",q["sku"],q["region"]))
    result={"schema":"anvil.ctde-placement-inventory.v1","gpu_count":GPU_COUNT,
            "policy":policy,"budget_usd":str(budget),"sku_scope":sku_scope,"inventory":inventory,"eligible":eligible,
            "allocation_attempted":False}
    report(result)
    return result

def select(pricing,*,policy,budget=MAX_COST,sku_scope=None,report=lambda _:None):
    result=discover(pricing,policy=policy,budget=budget,sku_scope=sku_scope,report=report)
    if not result["eligible"]:
        raise RuntimeError("no fundable compatible two-GPU capacity; no allocation")
    return result["eligible"][0]

def recheck(pricing,selected,*,policy,budget=MAX_COST,sku_scope=None):
    """Re-observe selected exact SKU/region immediately before consuming intent."""
    validate_policy(policy)
    sku=selected["sku"]
    if sku not in approved_scope(budget,sku_scope,policy):
        raise PermissionError("SKU outside hardware policy")
    catalog=pricing._request(BASE+"/catalog/gpus/"+quote(sku,safe="")+
        "?include=AVAILABILITY&product=POD&cloud=SECURE&count="+str(GPU_COUNT),"GET",None)
    match=[r for r in count_qualified_regions(catalog,sku) if r["region"]==selected["region"]]
    if len(match)!=1:raise RuntimeError("selected exact pair capacity lost; no allocation")
    q=pricing.quote_gpu(gpu_id=sku,datacenter_id=selected["region"],cloud="SECURE")
    if (q.gpu_id!=sku or q.datacenter_id!=selected["region"] or q.cloud!="SECURE"
        or type(q.gpu_memory_gb) is not int or q.gpu_memory_gb!=selected["vram_per_gpu_gb"]
        or q.gpu_memory_gb<policy["min_nominal_vram_gb"]):
        raise PermissionError("selected exact quote identity differs")
    rate=GPU_COUNT*usd(q.price_usd_per_hour)+DISK_ALLOWANCE
    if rate<=DISK_ALLOWANCE or rate>usd(selected["maximum_rate"]) or not fundable(pricing.account(),rate,LEASE_SECONDS,budget=budget):
        raise PermissionError("selected funding or price changed; no allocation")
    return dict(selected,stock=match[0]["stock"],maximum_rate=str(rate))
