"""Non-activating contract for separate inference allocation and watchdog.

This intentionally has no provider create/start implementation; it must not
be mistaken for a qualified provider controller. No old training release is
reused. The controller and independent watchdog must each evaluate these
conditions before admitting a future single allocation.
"""
from datetime import datetime, timezone, timedelta
from decimal import Decimal
from hashlib import sha256
import json
PLAN_REF="sha256:"+sha256(b"anvil.capability-smoke.v1:private-unshare-local-bind-global-bind-ro:no-model-no-writes").hexdigest()
GLOBAL="cmw51pjsk000007l9a0mv1jga"
SKU="NVIDIA RTX PRO 6000 Blackwell Server Edition"
RATE=Decimal("2.80")
LIMIT=Decimal("0.47")
SECONDS=600
RESERVE=240
STORAGE_RESERVE=Decimal("1.00") # conservative minimum, raise to verified actual liability

def ref(doc):
    return "sha256:"+sha256(json.dumps(doc,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

def validate_admission(scope,*,now,watchdog,live):
    if scope["plan_ref"]!=PLAN_REF or scope["global_volume"]!=GLOBAL or scope["gpu"]!=SKU:
        raise PermissionError("wrong inference scope")
    if scope["region"]=="EU-CZ-1" or scope["region"]!=live["region"] or live["global_available"] is not True:
        raise PermissionError("placement changed or Global unavailable")
    if scope.get("capability_only") is not True:raise PermissionError("not capability-only scope")
    if scope["training"] is not False or scope["promotion"] is not False or scope["max_allocations"]!=1:
        raise PermissionError("invalid inference scope")
    start=datetime.fromisoformat(scope["start"]);hard=datetime.fromisoformat(scope["hard_deadline"])
    work=datetime.fromisoformat(scope["work_deadline"])
    if any(t.tzinfo is None for t in (now,start,work,hard)) or not start<=now<work<=hard-timedelta(seconds=RESERVE) or (hard-start).total_seconds()>SECONDS:
        raise PermissionError("invalid bounded deadline")
    if watchdog["scope_ref"]!=ref(scope) or watchdog["independent"] is not True or watchdog["state"]!="armed" or watchdog["run_id"]==scope["controller_run_id"]:
        raise PermissionError("independent watchdog not armed")
    rate=Decimal(str(live["total_hourly_rate_usd"]))
    cost=rate*Decimal(str((hard-start).total_seconds()))/Decimal(3600)
    reserve=max(STORAGE_RESERVE,Decimal(str(live["storage_liability_usd"])))
    if not rate.is_finite() or not (0<rate<=RATE and cost<=LIMIT and Decimal(str(live["balance_usd"]))>=cost+reserve):
        raise PermissionError("funding or quoted rate differs")
    if live["existing_owned_pods"]!=[] or live["allocation_consumed"] is not False:
        raise PermissionError("existing or consumed allocation")
    return {"scope_ref":ref(scope),"max_cost_usd":str(cost),"storage_reserve_usd":str(reserve),
            "work_deadline":work.isoformat(),"hard_deadline":hard.isoformat()}

def admit_teardown(owned_ids, provider_readback, *, discovery_empty, operation_id):
    """No local process-exit as teardown proof. Independently look up every
    known ID plus discover by exact operation marker; no unrelated deletion."""
    if discovery_empty is not True or not operation_id:
        raise PermissionError("owned resources may remain")
    if set(provider_readback)!=set(owned_ids) or any(row!={"status":"absent","operation_id":operation_id} for row in provider_readback.values()):
        raise PermissionError("independent provider teardown not confirmed")
    return True
