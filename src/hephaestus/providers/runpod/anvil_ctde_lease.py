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
GPU_SKU="NVIDIA A40"

class CTDEPodIdentity(AnvilPodIdentity):
    @property
    def name(self):
        return BASE_NAME+"-"+self.operation_id[:32]

    def qualified(self,pod,*,region,sku,maximum_rate):
        self.owned(pod)
        gpu=pod.get("gpu") or {}
        return (sku==GPU_SKU and sku in GPU_NAMES and valid_region(region)
                and pod.get("cloud")=="SECURE" and pod.get("dataCenterId")==region
                and gpu.get("id")==sku and gpu.get("count")==GPU_COUNT
                and pod.get("image")==IMAGE and pod.get("mounts")==GlobalVolumeConfig(GLOBAL).mounts()
                and pod.get("disk")==DISK_GB
                and 0<usd(pod.get("costPerHr",pod.get("cost")))<=maximum_rate-DISK_ALLOWANCE)
