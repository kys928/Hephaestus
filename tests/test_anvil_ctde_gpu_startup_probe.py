"""Offline safety gates for the disposable, non-training GPU startup probe."""
import ast
import runpy
from pathlib import Path
from types import SimpleNamespace
from decimal import Decimal
from datetime import datetime,timezone
import pytest

ROOT=Path(__file__).resolve().parents[1]
NS=runpy.run_path(str(ROOT/"docs/operations/anvil-ctde-gpu-startup.py"))

def test_funding_and_ceiling():
    account=lambda balance,autopay=False:SimpleNamespace(credit_balance_usd=Decimal(balance),already_spending_usd_per_hour=Decimal(".07"),autopay_enabled=autopay)
    assert NS["funded"](account(".379"),Decimal("2.77"))
    assert not NS["funded"](account(".34"),Decimal("2.77"))
    assert not NS["funded"](account("10",True),Decimal("2.77"))
    assert not NS["funded"](account("10"),Decimal("2.81"))
    assert NS["MAX_RATE"]*Decimal(NS["LEASE"])/3600<=NS["MAX_COST"]
    assert NS["STARTUP"]==300 and NS["LEASE"]==390

def test_exact_startup_scope_and_distinct_intent():
    scope=NS["SCOPE"]
    assert scope["gpu_count"]==scope["maximum_pods"]==1
    assert scope["training"] is scope["persistent_export"] is False
    assert scope["role"]=="diagnosis" and scope["disk_gb"]==500
    assert NS["PLAN"]!=NS["CPU"]["STARTUP_PLAN"]

def test_request_has_exact_gpu_and_global_mount_and_no_training_plan():
    body=NS["request_body"]("a"*40,"b"*64,{},datetime.now(timezone.utc))
    assert body["gpu"]=={"id":NS["GPU_SKU"],"count":1}
    assert body["mounts"]=={"global":[{"volumeId":NS["GLOBAL"],"path":"/workspace-global"}]}
    assert body["dataCenterIds"]==["EU-CZ-1"]
    assert "ANVIL_SEQUENTIAL_PLAN_B64" not in body["env"]
    assert body["env"]["ANVIL_PREBUILT_RUNTIME"]=="1"
    assert body["image"]==NS["CPU"]["IMAGE"]
    ast.parse(body["cmd"][0])

def test_worker_only_calls_original_executor_for_setup():
    tree=ast.parse(NS["WORKER"])
    calls=[x for x in ast.walk(tree) if isinstance(x,ast.Call) and isinstance(x.func,ast.Name) and x.func.id=="original"]
    assert len(calls)==1
    assert b"study.run" not in NS["WORKER"] and b"optimizer.step" not in NS["WORKER"]

def test_partial_worker_receipt_cannot_pass():
    with pytest.raises(PermissionError):
        NS["verify_result"]({"schema":"anvil.gpu-startup-probe.v1","pod_id":"testpod","model_loaded":True},"testpod")


def test_original_global_mount_label_reproduces_failure_and_repair_uses_baked_vocabulary(tmp_path,monkeypatch):
    from anvil_live_pod_gateway import telemetry_emit,telemetry_batch
    worker=runpy.run_path(str(ROOT/"docs/operations/anvil-ctde-gpu-startup-worker.py"))
    path=tmp_path/"telemetry.jsonl";path.touch()
    monkeypatch.setenv("ANVIL_TELEMETRY_PATH",str(path))
    with pytest.raises(ValueError,match="invalid bounded telemetry event"):
        telemetry_emit("stage",rank=0,stage="global_mount")
    assert path.stat().st_size==0
    worker["emit_probe_stage"](telemetry_emit,"global_mount")
    rows=telemetry_batch(path,0)["events"]
    assert [r["stage"] for r in rows]==["acquired_cache_readback"]

def test_all_probe_stages_use_exact_baked_telemetry_vocabulary(tmp_path,monkeypatch):
    from anvil_live_pod_gateway import telemetry_emit,telemetry_batch
    worker=runpy.run_path(str(ROOT/"docs/operations/anvil-ctde-gpu-startup-worker.py"))
    path=tmp_path/"telemetry.jsonl";path.touch()
    monkeypatch.setenv("ANVIL_TELEMETRY_PATH",str(path))
    tree=ast.parse(NS["WORKER"])
    names=[x.args[0].value for x in ast.walk(tree) if isinstance(x,ast.Call)
           and isinstance(x.func,ast.Name) and x.func.id=="stage" and isinstance(x.args[0],ast.Constant)]
    assert {"cuda_probe","global_mount","model_manifest","model_staging","diagnosis_load","diagnosis_complete"}<=set(names)
    for name in names:worker["emit_probe_stage"](telemetry_emit,name)
    assert len(telemetry_batch(path,0)["events"])==len(names)
