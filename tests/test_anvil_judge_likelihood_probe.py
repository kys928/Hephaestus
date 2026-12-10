"""Offline probe safety and unchanged likelihood threshold."""
import ast,runpy
from pathlib import Path
from decimal import Decimal
from types import SimpleNamespace
from datetime import datetime,timezone
import pytest
ROOT=Path(__file__).resolve().parents[1]
C=runpy.run_path(str(ROOT/"docs/operations/anvil-ctde-judge-replay.py"))
W=runpy.run_path(str(ROOT/"docs/operations/anvil-ctde-judge-replay-worker.py"))

def test_scope_and_request():
    scope=C["SCOPE"]
    assert scope["role"]=="judge" and scope["optimizer_steps"]==0 and scope["persistent_export"] is False
    assert scope["protected_evaluation"] is False and scope["maximum_pods"]==scope["gpu_count"]==1
    assert C["LEASE"]==900 and C["MAX_RATE"]*Decimal(C["LEASE"])/3600==C["MAX_COST"]
    for region in C["REGIONS"]:
        body=C["request_body"]("a"*40,"b"*64,{},datetime.now(timezone.utc),region)
        assert body["dataCenterIds"]==[region] and body["image"]==C["IMAGE"]
        assert body["mounts"]=={"global":[{"volumeId":C["GLOBAL"],"path":"/workspace-global"}]}
        assert "ANVIL_SEQUENTIAL_PLAN_B64" not in body["env"]
        ast.parse(body["cmd"][0])
    with pytest.raises(PermissionError):
        C["request_body"]("a"*40,"b"*64,{},datetime.now(timezone.utc),"US-NC-2")
    assert not C["APPROVAL"].exists()

def test_funding():
    account=lambda n,a=False:SimpleNamespace(credit_balance_usd=Decimal(n),already_spending_usd_per_hour=Decimal(".09"),autopay_enabled=a)
    assert C["funded"](account(".78"),Decimal("2.80"))
    assert not C["funded"](account(".77"),Decimal("2.80"))
    assert not C["funded"](account("10",True),Decimal("2.80"))
    assert not C["funded"](account("10"),Decimal("2.81"))

def test_likelihood_gate():
    fn=W["likelihood_result"]
    assert fn(-1.09,-1.,10)["within_tolerance"]
    assert not fn(-1.11,-1.,10)["within_tolerance"]
    assert not fn(float("nan"),-1.,10)["within_tolerance"]
    assert fn(-1.5,-1.,300)["within_tolerance"]
    with pytest.raises(ValueError):fn(-1.,float("nan"),10)
    with pytest.raises(PermissionError):C["verify_result"]({},"pod")

def test_gateway_only_setup_and_fixed_probe():
    tree=ast.parse(C["WORKER"])
    calls=[x for x in ast.walk(tree) if isinstance(x,ast.Call) and isinstance(x.func,ast.Name) and x.func.id=="original"]
    assert len(calls)==1
    assert not any(isinstance(x,ast.Call) and isinstance(x.func,ast.Attribute) and x.func.attr in ("step","save_pretrained","save_role_checkpoint") for x in ast.walk(tree))
    assert b"study.run" not in C["WORKER"]

def test_baked_stage_vocabulary(tmp_path,monkeypatch):
    from anvil_live_pod_gateway import telemetry_emit,telemetry_batch
    path=tmp_path/"events.jsonl";path.touch();monkeypatch.setenv("ANVIL_TELEMETRY_PATH",str(path))
    tree=ast.parse(C["WORKER"])
    names=[x.args[0].value for x in ast.walk(tree) if isinstance(x,ast.Call)
           and isinstance(x.func,ast.Name) and x.func.id=="stage" and isinstance(x.args[0],ast.Constant)]
    for name in names:W["emit_probe_stage"](telemetry_emit,name)
    assert len(telemetry_batch(path,0)["events"])==len(names)
