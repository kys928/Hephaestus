"""Explicit one-use single 96 GB qualification scope; no allocation here."""
from decimal import Decimal
import re
from hephaestus.providers.runpod.anvil_live_lease import AnvilPodIdentity,IMAGE,GLOBAL
from hephaestus.providers.runpod.global_volume import GlobalVolumeConfig
from hephaestus.providers.runpod.cost_intelligence import usd
from hephaestus.providers.runpod.anvil_hardware import valid_region

BASE_NAME="hephaestus-anvil-ctde-sequential"
GPU_COUNT=1
DISK_GB=500
DISK_ALLOWANCE=Decimal("0.08")
LEASE_SECONDS=7200
RETAINED_SHORT_LEASE_SECONDS=6300
MAX_COST=Decimal("5.60")
MAX_RATE=MAX_COST*Decimal(3600)/LEASE_SECONDS
GPU_SKU="NVIDIA RTX PRO 6000 Blackwell Server Edition"
REGION_POLICY="any_compatible_secure_region"
STARTUP_SECONDS=300

def dedicated_image(value):
    return isinstance(value,str) and re.fullmatch(r"ghcr\.io/kys928/hephaestus-anvil-runtime@sha256:[a-f0-9]{64}",value) is not None

def fundable(account,rate,*,lease_seconds=LEASE_SECONDS):
    if type(lease_seconds) is not int or lease_seconds not in (LEASE_SECONDS,RETAINED_SHORT_LEASE_SECONDS):
        raise ValueError("lease outside admitted scope")
    hours=Decimal(lease_seconds)/Decimal(3600)
    return (not account.autopay_enabled and 0<rate<=MAX_RATE and rate*hours<=MAX_COST
        and account.credit_balance_usd>=(rate+account.already_spending_usd_per_hour)*hours+Decimal(".05"))

class SequentialPodIdentity(AnvilPodIdentity):
    @property
    def name(self):
        return BASE_NAME+"-"+self.operation_id[:32]

    def qualified(self,pod,*,region,sku,maximum_rate,image=IMAGE):
        if image!=IMAGE and not dedicated_image(image):raise PermissionError("unapproved runtime image reference")
        self.owned(pod)
        gpu=pod.get("gpu") or {}
        return (valid_region(region) and sku==GPU_SKU and pod.get("cloud")=="SECURE"
            and pod.get("dataCenterId")==region and gpu.get("id")==GPU_SKU and gpu.get("count")==1
            and pod.get("image")==image and pod.get("mounts")==GlobalVolumeConfig(GLOBAL).mounts()
            and pod.get("disk")==DISK_GB and 0<usd(pod.get("costPerHr",pod.get("cost")))<=maximum_rate-DISK_ALLOWANCE)
