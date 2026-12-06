"""Explicit one-use single 96 GB qualification scope; no allocation here."""
from decimal import Decimal
from hephaestus.providers.runpod.anvil_live_lease import AnvilPodIdentity,IMAGE,GLOBAL
from hephaestus.providers.runpod.global_volume import GlobalVolumeConfig
from hephaestus.providers.runpod.cost_intelligence import usd
from hephaestus.providers.runpod.anvil_hardware import valid_region

BASE_NAME="hephaestus-anvil-ctde-sequential"
GPU_COUNT=1
DISK_GB=500
DISK_ALLOWANCE=Decimal("0.08")
LEASE_SECONDS=7200
MAX_COST=Decimal("5.60")
MAX_RATE=MAX_COST*Decimal(3600)/LEASE_SECONDS
GPU_SKU="NVIDIA RTX PRO 6000 Blackwell Server Edition"
REGION_POLICY="any_compatible_secure_region"

def fundable(account,rate):
    return (not account.autopay_enabled and 0<rate<=MAX_RATE
        and account.credit_balance_usd>=(rate+account.already_spending_usd_per_hour)*2+Decimal(".05"))

class SequentialPodIdentity(AnvilPodIdentity):
    @property
    def name(self):
        return BASE_NAME+"-"+self.operation_id[:32]

    def qualified(self,pod,*,region,sku,maximum_rate):
        self.owned(pod)
        gpu=pod.get("gpu") or {}
        return (valid_region(region) and sku==GPU_SKU and pod.get("cloud")=="SECURE"
            and pod.get("dataCenterId")==region and gpu.get("id")==GPU_SKU and gpu.get("count")==1
            and pod.get("image")==IMAGE and pod.get("mounts")==GlobalVolumeConfig(GLOBAL).mounts()
            and pod.get("disk")==DISK_GB and 0<usd(pod.get("costPerHr",pod.get("cost")))<=maximum_rate-DISK_ALLOWANCE)
