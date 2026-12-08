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


def test_two_gpu_stock_cannot_be_inferred_from_max_count_or_one_gpu_stock():
    from hephaestus.providers.runpod.anvil_ctde_lease import count_qualified_regions
    # Actual sanitized shapes observed 2026-12-08.
    one={"id":GPU_SKU,"availability":"LOW","dataCenters":[
        {"id":"CA-MTL-1","availability":"LOW"},{"id":"EU-SE-1","availability":"LOW"}],
        "maxCount":{"secure":10,"community":1}}
    two=dict(one,availability="NONE",dataCenters=None)
    assert [r["region"] for r in count_qualified_regions(one)]==["EU-SE-1","CA-MTL-1"]
    assert count_qualified_regions(two)==[]

def test_count_aware_stock_rank_and_fail_closed():
    from hephaestus.providers.runpod.anvil_ctde_lease import count_qualified_regions
    data={"id":GPU_SKU,"availability":"HIGH","dataCenters":[
        {"id":"EU-SE-1","availability":"LOW"},{"id":"CA-MTL-1","availability":"HIGH"}]}
    assert [r["region"] for r in count_qualified_regions(data)]==["CA-MTL-1","EU-SE-1"]
    for bad in (dict(data,id="wrong"),dict(data,dataCenters=None),
                dict(data,dataCenters=[{"id":"EU-SE-1","availability":"UNKNOWN"}]),
                dict(data,dataCenters=data["dataCenters"]+[data["dataCenters"][0]])):
        with pytest.raises(PermissionError):count_qualified_regions(bad)
