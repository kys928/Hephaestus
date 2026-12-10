"""Inactive V2 one-shot controller scope and unchanged approval boundaries."""
import ast,runpy
from pathlib import Path
from datetime import datetime,timezone
from decimal import Decimal
import pytest
ROOT=Path(__file__).resolve().parents[1]
C=runpy.run_path(str(ROOT/"docs/operations/anvil-ctde-judge-replay-v2.py"))
OLD=runpy.run_path(str(ROOT/"docs/operations/anvil-ctde-judge-replay.py"))

def test_v2_scope_distinct_and_no_allocation_approval():
    scope=C["SCOPE"]
    assert C["PLAN"]!=OLD["PLAN"] and C["PLAN"]!=OLD["PRIOR_PROBE_PLAN"]
    assert scope["gpu_count"]==scope["maximum_pods"]==1 and scope["optimizer_steps"]==0
    assert scope["maximum_usd"]=="0.70" and scope["lease_seconds"]==900
    assert scope["persistent_export"] is scope["protected_evaluation"] is False
    assert scope["native_logits_diagnostic_only"] is True
    assert not C["APPROVAL"].exists()
    assert not (ROOT/".github/workflows"/C["WORKFLOW"]).exists()
    assert C["IMAGE"]!=OLD["IMAGE"]
    with pytest.raises(FileNotFoundError):C["require_source"]()

def test_request_exact_new_image_and_fixed_worker():
    from hashlib import sha256
    for region in C["REGIONS"]:
        body=C["request_body"]("a"*40,"b"*64,{},datetime.now(timezone.utc),region)
        assert body["image"]==C["IMAGE"] and body["dataCenterIds"]==[region]
        assert body["env"]["ANVIL_SOURCE_SHA256"]==C["SOURCE"]
        assert body["env"]["ANVIL_SETUP_PAYLOAD_SHA256"]==C["MANIFEST"]
        assert "ANVIL_SEQUENTIAL_PLAN_B64" not in body["env"]
        ast.parse(body["cmd"][0])
    assert sha256(C["WORKER"]).hexdigest()==C["SCOPE"]["worker_sha256"]
    with pytest.raises(PermissionError):
        C["request_body"]("a"*40,"b"*64,{},datetime.now(timezone.utc),"US-NC-2")

def test_controller_keeps_historical_custody_and_watchdog():
    source=(ROOT/"docs/operations/anvil-ctde-judge-replay-v2.py").read_text()
    assert 'historical["predecessor"](provider)' in source
    assert "verify_previous_oom(provider,mailbox(OOM_ACTIVATION),frozen)" in source
    assert "execute_and_retain(client,box" in source and "identity.cleanup(provider,known_ids=known)" in source
    assert "audit.active_watchdog(marker,lease_seconds=LEASE)" in source
    template=(ROOT/"docs/operations"/C["WORKFLOW"]).read_text()
    assert "hepaestus-ctde" not in template
    assert "hephaestus-ctde-disposable-gpu-single-writer" in template
    assert "Prime exact audit watchdog" in template and "Watch for exact audit Pod" in template
    assert "refs/heads/feature/anvil-integration" not in source

def test_v2_worker_excludes_optimizer_and_unsafe_replay():
    tree=ast.parse(C["WORKER"])
    assert not any(isinstance(x,ast.Call) and isinstance(x.func,ast.Attribute)
                   and x.func.attr in ("step","save_pretrained","save_role_checkpoint") for x in ast.walk(tree))
    assert b"cold_cached_grad_no_checkpoint" not in C["WORKER"]
    assert b"cold_full_grad_no_checkpoint" not in C["WORKER"]
