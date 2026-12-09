"""Prepared retained plan admission; all tests are offline and non-allocating."""
import json
from decimal import Decimal
from types import SimpleNamespace
import pytest
import anvil_ctde_sequential_control as c
from hephaestus.providers.runpod.anvil_ctde_sequential_lease import GPU_SKU
from hephaestus.providers.runpod.anvil_live_lease import GLOBAL
from hephaestus.providers.runpod.execution import RunPodApiError

def approved():
    return dict(json.loads(c.CANDIDATE.read_bytes())["launch"],activation_authorized=True,
        persistent_storage_approved=True,qualified_source="a"*40,cpu_run_id=123)

def test_exact_candidate_requires_separate_approval():
    x=approved();assert c.validate_launch_record(x)==x
    for changes in ({"activation_authorized":False},{"persistent_storage_approved":False},{"approved_regions":["US-NC-2"]},{"approved_regions":["EUR-IS-1","EUR-IS-2","US-NC-2"]},
        {"maximum_persistent_bytes":360000000001},{"lease_seconds":6300},{"maximum_rate_usd":"2.81"},
        {"worker":dict(x["worker"],campaign=dict(x["worker"]["campaign"],seed=314159))},
        {"protected_evaluation":True},{"production_promotion":True}):
        with pytest.raises(PermissionError):c.validate_launch_record(dict(x,**changes))

def test_region_selection_cannot_fallback():
    class Pricing:
        def _request(self,url,method,body):
            assert method=="GET"
            if "/global-volumes/" in url:return {"id":GLOBAL}
            if url.endswith("/datacenters"):return [{"id":"EU-CZ-1"},{"id":"EU-NL-1"}]
            region=url.split("/datacenters/")[1].split("?")[0]
            assert region=="EU-CZ-1"
            return {"id":region,"gpuAvailability":[{"id":GPU_SKU,"availability":"LOW"}]}
        def quote_gpu(self,**kw):
            assert kw["datacenter_id"]=="EU-CZ-1"
            return SimpleNamespace(gpu_memory_gb=96,price_usd_per_hour=Decimal("2.69"))
        def account(self):
            return SimpleNamespace(autopay_enabled=False,credit_balance_usd=Decimal("6"),already_spending_usd_per_hour=Decimal(".09"))
    assert c.placement(Pricing(),approved_region="EU-CZ-1")["region"]=="EU-CZ-1"
    with pytest.raises(RuntimeError):c.placement(Pricing(),approved_region="EU-SE-1")

def test_completed_startup_pods_must_be_absent_and_competing_startup_blocked():
    class Provider:
        present=None
        rows=[]
        def get_pod(self,pod):
            if pod==self.present:return {"id":pod}
            raise RunPodApiError("absent",status_code=404)
        def list_pods(self):return self.rows
    p=Provider();c.no_previous_pod(p)
    for pod in ("m2jlx6dcgwg9db","w5sb6y5exo6nox","d7bltlnxvddk17"):
        p.present=pod
        with pytest.raises(PermissionError):c.no_previous_pod(p)
    p.present=None;p.rows=[{"name":"hephaestus-anvil-image-pull-other"}]
    with pytest.raises(PermissionError):c.no_previous_pod(p)


def test_fenced_live_stock_can_select_iceland_but_not_unapproved_region():
    class Pricing:
        def _request(self,url,method,body):
            assert method=="GET"
            if "/global-volumes/" in url:return {"id":GLOBAL}
            if url.endswith("/datacenters"):return [{"id":r} for r in (*c.APPROVED_REGIONS,"US-NC-2")]
            region=url.split("/datacenters/")[1].split("?")[0]
            assert region in c.APPROVED_REGIONS
            stock="LOW" if region=="EUR-IS-1" else "NONE"
            return {"id":region,"gpuAvailability":[{"id":GPU_SKU,"availability":stock}]}
        def quote_gpu(self,**kw):
            assert kw["datacenter_id"]=="EUR-IS-1"
            return SimpleNamespace(gpu_memory_gb=96,price_usd_per_hour=Decimal("2.69"))
        def account(self):
            return SimpleNamespace(autopay_enabled=False,credit_balance_usd=Decimal("10"),already_spending_usd_per_hour=Decimal(".09"))
    x=approved()
    assert c.placement(Pricing(),approved_regions=x["approved_regions"])["region"]=="EUR-IS-1"
    with pytest.raises(PermissionError):c.region_fence(approved_region="EU-CZ-1",approved_regions=x["approved_regions"])
    with pytest.raises(PermissionError):c.region_fence(approved_regions=["EUR-IS-1","EUR-IS-1"])
    with pytest.raises(PermissionError):c.training_request(x,None,{"region":"US-NC-2"},None,None,None,None,None,None,None,None,None)
    with pytest.raises(RuntimeError):c.placement(Pricing(),approved_regions=["EU-CZ-1"])

def test_watchdog_rejects_out_of_fence_intent():
    from datetime import datetime,timezone,timedelta
    from hephaestus.providers.runpod.anvil_ctde_sequential_lease import SequentialPodIdentity
    x=approved();identity=SequentialPodIdentity("a"*40);plan="sha256:"+"b"*64
    now=datetime.now(timezone.utc)
    intent={"activation":identity.marker,"operation_id":identity.operation_id,"plan_ref":plan,
        "gpu_count":1,"sku":GPU_SKU,"maximum_usd":"5.60","lease_seconds":7200,"disk_gb":500,
        "region":"EUR-IS-1","maximum_rate":"2.77","image":x["runtime_image"],
        "setup_payload_sha256":x["runtime_manifest_sha256"],"startup_started":now.isoformat(),
        "startup_deadline":(now+timedelta(seconds=300)).isoformat(),"deadline":(now+timedelta(seconds=6840)).isoformat()}
    kwargs=dict(identity=identity,plan=plan,image=x["runtime_image"],approved_regions=x["approved_regions"])
    assert c.validate_intent(intent,**kwargs)["region"]=="EUR-IS-1"
    with pytest.raises(PermissionError):c.validate_intent(dict(intent,region="US-NC-2"),**kwargs)
