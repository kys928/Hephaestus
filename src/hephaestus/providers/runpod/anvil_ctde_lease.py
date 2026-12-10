"""Exact multi-GPU disposable qualification resource; never owns other Pods."""
from decimal import Decimal
from hephaestus.providers.runpod.anvil_live_lease import AnvilPodIdentity,IMAGE,GLOBAL
from hephaestus.providers.runpod.global_volume import GlobalVolumeConfig
from hephaestus.providers.runpod.anvil_hardware import GPU_NAMES,valid_region
from hephaestus.providers.runpod.cost_intelligence import usd

BASE_NAME="hephaestus-anvil-ctde-qualification"
GPU_COUNT=2
DISK_GB=100
DISK_ALLOWANCE=Decimal(".02")
LEASE_SECONDS=3600
MAX_COST=Decimal("1.30")
GPU_SKU="NVIDIA A40"  # historical exact-SKU baseline, not a deployment constraint
MIN_NOMINAL_GB=48
SUPPORTED_COMPUTE_CAPABILITIES=((8,0),(8,6),(8,9))


def hardware_policy():
    """Candidate admission, not GPU certification. Preserve single-node two-rank topology."""
    return {"schema":"anvil.ctde-hardware-policy.v1","gpu_count":GPU_COUNT,
            "min_nominal_vram_gb":MIN_NOMINAL_GB,"min_actual_vram_bytes":44*1024**3,
            "compute_capabilities":[list(x) for x in SUPPORTED_COMPUTE_CAPABILITIES],
            "bf16_required":True,"single_node":True,"homogeneous":True,
            "cloud":"SECURE","allowed_skus":sorted(GPU_NAMES),"disk_gb":DISK_GB}


class CTDEPodIdentity(AnvilPodIdentity):
    @property
    def name(self):
        return BASE_NAME+"-"+self.operation_id[:32]

    def qualified(self,pod,*,region,sku,maximum_rate):
        self.owned(pod)
        gpu=pod.get("gpu") or {}
        return (sku in hardware_policy()["allowed_skus"] and valid_region(region)
                and pod.get("cloud")=="SECURE" and pod.get("dataCenterId")==region
                and gpu.get("id")==sku and gpu.get("count")==GPU_COUNT
                and pod.get("image")==IMAGE and pod.get("mounts")==GlobalVolumeConfig(GLOBAL).mounts()
                and pod.get("disk")==DISK_GB
                and 0<usd(pod.get("costPerHr",pod.get("cost")))<=maximum_rate-DISK_ALLOWANCE)


def count_qualified_regions(catalog,sku=GPU_SKU):
    """Filter the exact count=GPU_COUNT, SECURE, POD availability response.

    The caller must request the count explicitly; maxCount is a catalog
    configuration limit, not a reservation or live contiguous capacity.
    """
    if not isinstance(catalog,dict) or sku not in hardware_policy()["allowed_skus"] or catalog.get("id")!=sku:
        raise PermissionError("exact GPU catalog identity differs")
    rows=catalog.get("dataCenters")
    if catalog.get("availability")=="NONE" and rows in (None,[]):
        return []
    if not isinstance(rows,list):
        raise PermissionError("count-aware datacenter availability absent")
    seen=set()
    candidates=[]
    for row in rows:
        if not isinstance(row,dict) or not valid_region(row.get("id")):
            raise PermissionError("invalid count-aware region identity")
        region=row["id"]
        if region in seen:raise PermissionError("duplicate count-aware region")
        seen.add(region)
        stock=row.get("availability")
        if stock in ("HIGH","MEDIUM","LOW"):
            candidates.append({"region":region,"stock":stock})
        elif stock!="NONE":
            raise PermissionError("unknown count-aware stock status")
    # Prefer the previously successful two-A40 site only on equal stock.
    return sorted(candidates,key=lambda q:({"HIGH":0,"MEDIUM":1,"LOW":2}[q["stock"]],q["region"]!="EU-SE-1",q["region"]))
