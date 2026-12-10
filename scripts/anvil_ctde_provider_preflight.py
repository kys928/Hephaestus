"""Read-only authenticated CTDE provider preflight. No allocation."""
from dataclasses import asdict
from decimal import Decimal
import json,os
from hephaestus.providers.runpod.cost_intelligence import ReadOnlyRunPodPricing,REST_URL,usd
from hephaestus.providers.runpod.anvil_live_lease import GLOBAL,REGIONAL
from hephaestus.providers.runpod.anvil_hardware import GPU_NAMES,valid_region
from hephaestus.providers.runpod.config import RunPodConfig
from hephaestus.providers.runpod.execution import RunPodExecutionAdapter
from hephaestus.infrastructure.secrets import EnvironmentSecretsProvider
from pathlib import Path
from tempfile import TemporaryDirectory
from concurrent.futures import ThreadPoolExecutor

def main():
    q=ReadOnlyRunPodPricing(bearer_token=os.environ["RUNPOD_API_KEY"])
    base="https://api.runpod.io/v2"
    volume=q._request(base+"/global-volumes/"+GLOBAL,"GET",None)
    if volume.get("id")!=GLOBAL:raise PermissionError("Global volume mismatch")
    account=q.account()
    print("CTDE_ACCOUNT="+json.dumps(asdict(account),default=str,sort_keys=True),flush=True)
    raw=q._request(REST_URL,"GET",None)["gpus"]
    eligible={x["id"]:(x["memory"],usd(x["price"]["secure"])) for x in raw if x.get("id") in GPU_NAMES and x.get("secure") is True and x.get("memory",0)>=48 and x.get("price",{}).get("secure")}
    regions=q._request(base+"/catalog/datacenters","GET",None)
    regions=regions.get("dataCenters",regions.get("datacenters",[])) if isinstance(regions,dict) else regions
    def inspect(row):
        region=row["id"]
        try:
            d=q._request(base+"/catalog/datacenters/"+region+"?include=GPU_AVAILABILITY","GET",None)
            if d.get("id")!=region:raise ValueError("region differs")
            return [{"region":region,"sku":x["id"],"vram_gb":eligible[x["id"]][0],
                     "per_gpu_hour_usd":str(eligible[x["id"]][1]),
                     "two_gpu_hour_usd_excluding_disk":str(2*eligible[x["id"]][1]),
                     "stock":x["availability"],"actual_two_gpu_allocation_verified":False}
                    for x in d.get("gpuAvailability",[]) if x.get("id") in eligible and x.get("availability") in ("LOW","MEDIUM","HIGH")]
        except Exception as e:
            return [{"region":region,"error":type(e).__name__}]
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows=[x for group in pool.map(inspect,[r for r in regions if valid_region(r.get("id"))]) for x in group]
    candidates=sorted([x for x in rows if "sku" in x],key=lambda x:(Decimal(x["two_gpu_hour_usd_excluding_disk"]),x["region"],x["sku"]))
    config=RunPodConfig("EU-CZ-1",REGIONAL,"https://s3api-eu-cz-1.runpod.io",base)
    with TemporaryDirectory() as tmp:
        provider=RunPodExecutionAdapter(config,EnvironmentSecretsProvider(),state_root=Path(tmp))
        pods=provider.list_pods()
    print("CTDE_PROVIDER_PREFLIGHT="+json.dumps({"global_volume_verified":True,
        "candidate_catalog":candidates,"region_read_errors":[x for x in rows if "error" in x],
        "existing_pod_count":len(pods),"allocation_attempted":False,"catalog_stock_does_not_confirm_two_gpu_capacity":True},sort_keys=True),flush=True)

if __name__=="__main__":main()
