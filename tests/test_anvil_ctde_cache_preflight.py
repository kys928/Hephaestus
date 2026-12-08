"""Atomic pre-NCCL cache gate and bounded diagnostics."""
import ast
import importlib.util
from copy import deepcopy
from datetime import datetime,timedelta,timezone
from pathlib import Path
from subprocess import CompletedProcess
import pytest

ROOT=Path(__file__).resolve().parents[1]
def script(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/"scripts"/(name+".py"))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module
m=script("anvil_ctde_cache_preflight")
POD="actualpod123"
PRIORITY="a"*64
def receipt():
    return {"schema":"anvil.ctde-cache-preflight.v1","pod_id":POD,
        "priority_manifest_sha256":PRIORITY,"priority_verified":True,"seconds":1200.0,
        "acquired_cache":{"manifest_ref":m.ACQUIRED_REF,"files":34,"bytes":32101346632,
            "all_sha256_verified":True,"index_verified":True,"receipt_sha256":m.ACQUIRED_RECEIPT}}

def test_delayed_rank_zero_receipt_does_not_consume_collective_timeout(tmp_path):
    now=datetime(2026,12,8,tzinfo=timezone.utc)
    clock=[now]
    path=tmp_path/"cache-preflight.json"
    def pause(seconds):
        clock[0]+=timedelta(seconds=seconds)
        if (clock[0]-now).total_seconds()>=1200 and not path.exists():
            m.publish(path,receipt())
    assert m.await_preflight(path,pod=POD,priority_ref=PRIORITY,deadline=now+timedelta(seconds=1500),
        now=lambda:clock[0],pause=pause)==receipt()
    assert (clock[0]-now).total_seconds()==1200

def test_missing_receipt_times_out_and_never_admits(tmp_path):
    now=datetime(2026,12,8,tzinfo=timezone.utc);clock=[now]
    def pause(seconds):clock[0]+=timedelta(seconds=seconds)
    with pytest.raises(TimeoutError):
        m.await_preflight(tmp_path/"absent.json",pod=POD,priority_ref=PRIORITY,
            deadline=now+timedelta(seconds=3),now=lambda:clock[0],pause=pause)

@pytest.mark.parametrize("key,value",[("pod_id","anotherpod"),("priority_verified",False),
    ("priority_manifest_sha256","b"*64),("seconds",float("inf"))])
def test_preflight_identity_fails_closed(key,value):
    doc=receipt();doc[key]=value
    with pytest.raises(PermissionError):m.validate_preflight(doc,pod=POD,priority_ref=PRIORITY)

@pytest.mark.parametrize("key,value",[("files",33),("bytes",0),("all_sha256_verified",False),
    ("index_verified",False),("receipt_sha256","bad")])
def test_no_integrity_relaxation(key,value):
    doc=receipt();doc["acquired_cache"][key]=value
    with pytest.raises(PermissionError):m.validate_preflight(doc,pod=POD,priority_ref=PRIORITY)

def test_atomic_progress_and_link_refusal(tmp_path):
    p=tmp_path/"cache-preflight.json"
    m.publish(p,receipt())
    assert not p.with_suffix(".tmp").exists()
    link=tmp_path/"link.json";link.symlink_to(p)
    with pytest.raises(PermissionError):
        m.await_preflight(link,pod=POD,priority_ref=PRIORITY,
            deadline=datetime.now(timezone.utc)+timedelta(seconds=10))

def test_worker_preflight_precedes_group_initialization():
    tree=ast.parse((ROOT/"scripts"/"anvil_ctde_gpu_worker.py").read_text())
    main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="main")
    calls={n.func.id:n.lineno for n in ast.walk(main) if isinstance(n,ast.Call)
           and isinstance(n.func,ast.Name) and n.func.id in {"stage_active_cache","historical_acquisition","await_preflight","init_group"}}
    assert calls["stage_active_cache"]<calls["await_preflight"]<calls["init_group"]
    assert calls["historical_acquisition"]<calls["await_preflight"]

def test_fixed_native_failure_categories_without_raw_output():
    g=script("anvil_live_pod_gateway")
    for raw,reason in [(b"Watchdog caught collective operation timeout secret","nccl_collective_timeout"),
        (b"Signal 6 (SIGABRT) secret","worker_signal_exit"),
        (b"cache preflight wait deadline reached secret","cache_preflight_timeout")]:
        result=g.command_failure("cuda_qualification",CompletedProcess([],1,b"ANVIL_WORKER_STAGE=acquired_controller_verified\n",raw))
        assert result.detail["reason"]==reason
        assert "secret" not in repr(result.detail)


def active_receipt():
    return {"schema":"anvil.ctde-cache-preflight.v2","pod_id":POD,"priority_manifest_sha256":PRIORITY,
        "seconds":10.0,"active_cache":{"manifest_sha256":PRIORITY,"roles":["diagnosis","planner"],
            "files":26,"bytes":25602848544,"source_sha256_verified_during_copy":True,"local_index_verified":True,
            "local_independent_full_readback":False,"workers":4,"seconds":9.0},
        "acquired_cache":{"manifest_ref":m.ACQUIRED_REF,"receipt_sha256":m.ACQUIRED_RECEIPT,
            "historical_files":34,"historical_bytes":32101346632,"verification":"historical_receipt_only",
            "fresh_payload_verification":False,"deferred_roles":["controller","evaluator","judge"]}}

def test_active_receipt_admits_only_actual_verification(tmp_path):
    p=tmp_path/"active.json";doc=active_receipt();m.publish(p,doc)
    assert m.await_preflight(p,pod=POD,priority_ref=PRIORITY,deadline=datetime.now(timezone.utc)+timedelta(seconds=5),
        schema="anvil.ctde-cache-preflight.v2")==doc
    with pytest.raises(PermissionError):m.validate_active_preflight(receipt(),pod=POD,priority_ref=PRIORITY)
    for section,key,value in [("active_cache","files",25),("active_cache","source_sha256_verified_during_copy",False),
            ("active_cache","local_index_verified",False),("active_cache","bytes",0),
            ("acquired_cache","fresh_payload_verification",True),("acquired_cache","receipt_sha256","wrong")]:
        bad=deepcopy(doc);bad[section][key]=value
        with pytest.raises(PermissionError):m.validate_active_preflight(bad,pod=POD,priority_ref=PRIORITY)
