"""No provider calls: exact multi-GPU lease identity and fail-closed readback."""
from decimal import Decimal
from copy import deepcopy
from hephaestus.providers.runpod.anvil_ctde_lease import CTDEPodIdentity,DISK_GB,GPU_COUNT,GPU_SKU
from hephaestus.providers.runpod.anvil_live_lease import IMAGE,GLOBAL
from hephaestus.providers.runpod.global_volume import GlobalVolumeConfig
import pytest

def test_exact_two_gpu_identity():
    identity=CTDEPodIdentity("a"*40)
    pod={"name":identity.name,"id":"actualpod123","env":{"ANVIL_LIVE_ACTIVATION":identity.marker,
        "HEPHAESTUS_OPERATION_ID":identity.operation_id,"HEPHAESTUS_REQUEST_SHA256":"b"*64},
        "cloud":"SECURE","gpu":{"id":GPU_SKU,"count":GPU_COUNT},"image":IMAGE,
        "mounts":GlobalVolumeConfig(GLOBAL).mounts(),"dataCenterId":"CA-MTL-1","disk":DISK_GB,"costPerHr":1.18}
    kwargs=dict(region="CA-MTL-1",sku=GPU_SKU,maximum_rate=Decimal("1.20"))
    assert identity.qualified(pod,**kwargs)
    for change in ({"gpu":{"id":GPU_SKU,"count":1}},{"disk":20},{"costPerHr":1.21},{"dataCenterId":"EU-SE-1"}):
        assert not identity.qualified(dict(pod,**change),**kwargs)
    with pytest.raises(PermissionError):identity.qualified(dict(pod,name="other-pod"),**kwargs)
