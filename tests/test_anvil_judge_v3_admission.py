"""Offline V3 admission and V2 immutable evidence verification."""
import ast,runpy,json
from copy import deepcopy
from pathlib import Path
from datetime import datetime,timezone
from types import SimpleNamespace
import pytest
from hephaestus.schemas.anvil_ctde import digest
from hephaestus.providers.runpod.execution import RunPodApiError
ROOT=Path(__file__).resolve().parents[1]
C=runpy.run_path(str(ROOT/"docs/operations/anvil-ctde-judge-numerics.py"))
F=json.loads((ROOT/C["V2_PATH"]).read_bytes())
S=F["controller"]["result"]["evidence"]["sample"]
POD="testpod123"
M=dict(allocated_bytes=10,reserved_bytes=20,peak_allocated_bytes=15,peak_reserved_bytes=25,free_bytes=95*1024**3,total_bytes=96*1024**3)
def fixture():
    rows=[];trace=[1,13,16,17,19,31]
    terms=[S["old_logprob"]]+[0.]*(S["sample_tokens"]-1)
    for phase in C["PHASES"]:
        rows.append(dict(phase=phase,status="started",memory=dict(M),seconds=None,data=None))
        if phase=="fresh_candidate":
            d=dict(mode="full",precision="bf16",attention="sdpa",tokens=31,sample_ref="sha256:"+"a"*64,
                sampled_total=-2.,replay_total=-2.,absolute_delta=0.,tolerance=.1,within_tolerance=True,
                backward_executed=True,finite_nonzero_grad=True,gradient_tensor_count=100,checkpoint_layers=32)
        else:
            d=dict(cached_terms=terms.copy(),full_terms=terms.copy(),cached_total=S["old_logprob"],
                full_total=S["old_logprob"],absolute_delta=0.)
            if phase=="original":d.update(attention="sdpa",tf32_matmul=False,tf32_cudnn=True,matmul_precision="highest")
            else:
                p,a=phase.split("_")
                d.update(precision=p,attention=a,max_token_delta=0.,layer_differences=[
                    dict(layer=l,position=i,max_abs=0.,relative_l2=0.) for l in range(32) for i in trace])
        rows.append(dict(phase=phase,status="completed",memory=dict(M),seconds=1.,data=d))
    result={k:v for k,v in C["IDENTITY"].items() if k not in ("schema","alternate")}
    result.update(schema="anvil.judge-numerics.v1",pod_id=POD,adapter_sha256=C["JUDGE_ADAPTER_SHA256"],
        policy_ref=S["policy_ref"],sample_ref=S["sample_ref"],same_v2_sample=True,trace_positions=trace,
        parameter_count=3836021760,vram_bytes=96*1024**3)
    return dict(schema="anvil.judge-numerics-envelope.v1",status="completed",sample=deepcopy(S),phase_receipts=rows,result=result)

def test_scope_and_no_activation():
    assert not C["APPROVAL"].exists() and not (ROOT/".github/workflows"/C["WORKFLOW"]).exists()
    assert C["SCOPE"]["optimizer_steps"]==0 and C["SCOPE"]["production_qualification"] is False
    assert C["SCOPE"]["maximum_usd"]=="0.70" and C["SCOPE"]["lease_seconds"]==900
    assert C["SCOPE"]["fresh_candidate_token_cap"]==32
    assert C["PLAN"]!=C["V2_PLAN"]
    ast.parse(C["WORKER"])
    with pytest.raises(FileNotFoundError):C["require_source"]()

def test_full_matrix_candidate_is_not_production():
    e=C["verify_numerics"](fixture(),POD)
    assert e["candidate_backward_passed"] and e["same_v2_sample"] and not e["production_qualified"]

@pytest.mark.parametrize("kind",["adapter","trace","candidate","pod","sample","peak","gradient"])
def test_tampering_rejected(kind):
    f=fixture()
    if kind=="adapter":f["result"]["adapter_sha256"]="b"*64
    if kind=="trace":f["phase_receipts"][3]["data"]["layer_differences"].pop()
    if kind=="candidate":f["phase_receipts"][-1]["data"]["precision"]="fp32"
    if kind=="pod":f["result"]["pod_id"]="wrong"
    if kind=="sample":f["result"]["sample_ref"]="sha256:"+"b"*64
    if kind=="peak":f["phase_receipts"][1]["memory"]["peak_allocated_bytes"]=14
    if kind=="gradient":f["phase_receipts"][-1]["data"]["gradient_tensor_count"]=0
    with pytest.raises((ValueError,PermissionError)):C["verify_numerics"](f,POD)

def test_partial_is_nonqualifying():
    f=fixture();f.update(status="timeout",result=None,phase_receipts=f["phase_receipts"][:9])
    r=C["verify_numerics"](f,POD)
    assert len(r["phase_receipts"])==9 and not r["candidate_backward_passed"] and not r["production_qualified"]

def test_v2_custody_and_exact_seed():
    t=F["controller"];w=F["watchdog"];r=t["result"]
    receipt=dict(schema="anvil.judge-controller-receipt.v2",activation=C["V2_ACTIVATION"],
        plan_ref=C["V2_PLAN"],pod_id=C["V2_POD"],evidence=r["evidence"])
    assert S["sample_seed"]==592480984012387933
    assert digest(receipt)==C["V2_RECEIPT"]
    docs={"terminal-request":t,"terminal-review":w,"telemetry-000000":receipt}
    box=SimpleNamespace(allocation_intent=lambda _:dict(activation=C["V2_ACTIVATION"],plan_ref=C["V2_PLAN"],
        placement=t["scope"],region="EU-CZ-1",rate="2.77"),read_message=lambda k:docs[k])
    def absent(pod):
        assert pod==C["V2_POD"]
        raise RunPodApiError("absent",status_code=404)
    C["verify_previous_v2"](SimpleNamespace(get_pod=absent),box,F)
    with pytest.raises(PermissionError):C["verify_previous_v2"](SimpleNamespace(get_pod=lambda _:{}),box,F)
    docs["telemetry-000000"]=dict(receipt,pod_id="wrong")
    with pytest.raises(PermissionError):C["verify_previous_v2"](SimpleNamespace(get_pod=absent),box,F)
