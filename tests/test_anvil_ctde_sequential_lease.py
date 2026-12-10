"""Single-GPU lease and funding contract; no provider calls."""
from decimal import Decimal
from hephaestus.providers.runpod.anvil_ctde_sequential_lease import *
from hephaestus.providers.runpod.cost_intelligence import RunPodAccountObservation
def test_scope_and_two_hour_funding():
    assert GPU_COUNT==1 and DISK_GB==500 and MAX_RATE==Decimal("2.80")
    enough=RunPodAccountObservation(Decimal("6.0"),Decimal(".07"),False)
    assert fundable(enough,Decimal("2.77"))
    assert not fundable(enough,Decimal("2.81"))
    assert not fundable(RunPodAccountObservation(Decimal("5.60"),Decimal(".07"),False),Decimal("2.77"))
    assert not fundable(RunPodAccountObservation(Decimal("100"),Decimal(".07"),True),Decimal("2.77"))
    identity=SequentialPodIdentity("a"*40)
    pod={"id":"abcd","name":identity.name,"env":{"ANVIL_LIVE_ACTIVATION":"a"*40,
        "HEPHAESTUS_OPERATION_ID":identity.operation_id,"HEPHAESTUS_REQUEST_SHA256":"b"*64},
        "cloud":"SECURE","dataCenterId":"US-NC-2","gpu":{"id":GPU_SKU,"count":1},
        "image":IMAGE,"mounts":GlobalVolumeConfig(GLOBAL).mounts(),"disk":500,"costPerHr":"2.69"}
    assert identity.qualified(pod,region="US-NC-2",sku=GPU_SKU,maximum_rate=Decimal("2.77"))
    assert not identity.qualified(dict(pod,disk=100),region="US-NC-2",sku=GPU_SKU,maximum_rate=Decimal("2.77"))
    assert not identity.qualified(pod,region="US-NC-3",sku=GPU_SKU,maximum_rate=Decimal("2.77"))

    assert identity.qualified(dict(pod,dataCenterId="EU-SE-1"),region="EU-SE-1",sku=GPU_SKU,maximum_rate=Decimal("2.77"))
    assert not identity.qualified(dict(pod,dataCenterId="invalid"),region="invalid",sku=GPU_SKU,maximum_rate=Decimal("2.77"))


def test_retained_short_lease_requires_full_funding_and_preserves_rate_cap():
    account=RunPodAccountObservation(Decimal("5.142239337"),Decimal(".07"),False)
    assert not fundable(account,Decimal("2.77"))
    assert fundable(account,Decimal("2.77"),lease_seconds=RETAINED_SHORT_LEASE_SECONDS)
    assert not fundable(RunPodAccountObservation(Decimal("5.00"),Decimal(".07"),False),Decimal("2.77"),lease_seconds=RETAINED_SHORT_LEASE_SECONDS)
    assert not fundable(account,Decimal("2.81"),lease_seconds=RETAINED_SHORT_LEASE_SECONDS)
    assert not fundable(RunPodAccountObservation(Decimal("100"),Decimal(".07"),True),Decimal("2.77"),lease_seconds=RETAINED_SHORT_LEASE_SECONDS)
    import pytest
    with pytest.raises(ValueError):fundable(account,Decimal("2.77"),lease_seconds=7201)
    assert MAX_RATE*Decimal(RETAINED_SHORT_LEASE_SECONDS)/3600==Decimal("4.90")
