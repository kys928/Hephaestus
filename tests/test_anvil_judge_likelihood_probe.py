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


def test_judge_stage_uses_actual_acquired_cache_not_priority(tmp_path):
    import json
    from hashlib import sha256
    from datetime import timedelta
    from anvil_ctde_active_cache import ACQUIRED_PREFIX
    from anvil_ctde_sequential_stage import PRIORITY_DIR
    entry={"model_id":"microsoft/Phi-4-mini-instruct","revision":"cfbefacb99257ffa30c83adab238a50856ac3083","files":{}}
    relative=Path("models--microsoft--Phi-4-mini-instruct")/"snapshots"/entry["revision"]
    volume=SimpleNamespace(mount_path=tmp_path/"global")
    src=volume.mount_path/ACQUIRED_PREFIX/relative
    src.mkdir(parents=True)
    header=json.dumps({"weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}).encode()
    payloads={"model.safetensors":len(header).to_bytes(8,"little")+header+b"\x00\x00\x80\x3f",
              "model.safetensors.index.json":json.dumps({"weight_map":{"weight":"model.safetensors"}}).encode()}
    for name,payload in payloads.items():
        (src/name).write_bytes(payload)
        entry["files"][name]={"bytes":len(payload),"sha256":sha256(payload).hexdigest()}
    assert not (volume.mount_path/PRIORITY_DIR/relative).exists()
    cache=tmp_path/"scratch"
    deadline=datetime.now(timezone.utc)+timedelta(seconds=30)
    reports=[]
    assert W["stage_judge_snapshot"](entry,cache,volume,deadline,progress=lambda **r:reports.append(r))==(sum(map(len,payloads.values())),2)
    assert reports[-1]["files"]==2
    for name,payload in payloads.items():
        assert (cache/relative/name).read_bytes()==(src/name).read_bytes()==payload
    # Deliberately corrupt a source byte; never admit it to a new snapshot.
    (src/"model.safetensors").write_bytes(payloads["model.safetensors"][:-1]+b"\x00")
    with pytest.raises(ValueError,match="differs from manifest"):
        W["stage_judge_snapshot"](entry,tmp_path/"corrupt",volume,deadline)

def test_previous_probe_is_distinct_consumed_scope():
    assert C["PLAN"]!=C["PRIOR_PROBE_PLAN"]
    assert C["SCOPE"]["campaign"]=="20261210-judge-likelihood-02"
    import json
    from hephaestus.schemas.anvil_ctde import digest
    frozen=json.loads((ROOT/C["PRIOR_PROBE_PATH"]).read_bytes())
    assert digest(frozen["controller"]["scope"])==C["PRIOR_PROBE_PLAN"]
    assert frozen["controller"]["known"]==frozen["watchdog"]["known"]==[C["PRIOR_PROBE_POD"]]
