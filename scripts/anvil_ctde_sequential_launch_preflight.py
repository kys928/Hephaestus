"""Read-only authenticated exact 96 GB GPU catalog and funding check."""
import json,os
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from hephaestus.providers.runpod.cost_intelligence import ReadOnlyRunPodPricing
from hephaestus.providers.runpod.anvil_live_lease import GLOBAL,REGIONAL
from hephaestus.providers.runpod.anvil_hardware import valid_region

SKU="NVIDIA RTX PRO 6000 Blackwell Server Edition"
def main():
    q=ReadOnlyRunPodPricing(bearer_token=os.environ["RUNPOD_API_KEY"])
    base="https://api.runpod.io/v2"
    volume=q._request(base+"/global-volumes/"+GLOBAL,"GET",None)
    if volume.get("id")!=GLOBAL:raise PermissionError("Global Volume differs")
    # Only numeric capacity and billing metadata; never dump provider account or credentials.
    regional=q._request(base+"/network-volumes/"+REGIONAL,"GET",None)
    if regional.get("id")!=REGIONAL:raise PermissionError("regional volume differs")
    fields=("size","sizeGb","usedBytes","sizeBytes","usageBytes","costPerHr","storageBytes")
    def capacity(v):
        return {k:v[k] for k in fields if k in v and type(v[k]) in (int,float)}
    print("CTDE_STORAGE_PREFLIGHT="+json.dumps({"global":capacity(volume),"regional":capacity(regional),
        "regional_datacenter":regional.get("dataCenterId"),"global_fields":sorted(volume.keys()),
        "regional_fields":sorted(regional.keys()),"no_mutation":True},sort_keys=True),flush=True)
    rows=q._request(base+"/catalog/datacenters","GET",None)
    rows=rows.get("dataCenters",rows.get("datacenters",[])) if isinstance(rows,dict) else rows
    def observe(region):
        try:
            d=q._request(base+"/catalog/datacenters/"+region+"?include=GPU_AVAILABILITY","GET",None)
            if d.get("id")!=region:return {"region":region,"error":"identity"}
            hits=[x for x in d.get("gpuAvailability",[]) if x.get("id")==SKU]
            if len(hits)!=1:return None
            return {"region":region,"stock":hits[0].get("availability")}
        except Exception as e:return {"region":region,"error":type(e).__name__}
    with ThreadPoolExecutor(max_workers=4) as pool:
        observed=[r for r in pool.map(observe,sorted({r["id"] for r in rows if valid_region(r.get("id"))})) if r]
    candidates=[r for r in observed if r.get("stock") in ("HIGH","MEDIUM","LOW")]
    candidates.sort(key=lambda r:({"HIGH":0,"MEDIUM":1,"LOW":2}[r["stock"]],r["region"]))
    account=q.account()
    report={"global_volume_verified":True,"sku":SKU,"stock":candidates,"autopay_enabled":account.autopay_enabled,
            "allocation_attempted":False,"catalog_is_not_allocation":True,
            "region_errors":[r for r in observed if "error" in r]}
    if candidates:
        quote=q.quote_gpu(gpu_id=SKU,datacenter_id=candidates[0]["region"])
        if quote.gpu_memory_gb!=96:raise ValueError("exact 96 GB GPU required")
        rate=quote.price_usd_per_hour
        # Estimates only: never extend the historical paid lease's authority.
        disk=Decimal("0.08")  # illustrative 500 GB scratch, conservative monthly divisor
        total=rate+disk
        report.update(per_gpu_hour_usd=str(rate),vram_gb=96,
              estimated_disk_hour_usd=str(disk),estimated_total_hour_usd=str(total),
              estimates_only=True,
              funding={str(h):not account.autopay_enabled and
                  account.credit_balance_usd >= (total+account.already_spending_usd_per_hour)*h+Decimal("0.05")
                  for h in (1,2,4)})
    print("CTDE_SEQUENTIAL_PROVIDER_PREFLIGHT="+json.dumps(report,sort_keys=True),flush=True)
if __name__=="__main__":main()
