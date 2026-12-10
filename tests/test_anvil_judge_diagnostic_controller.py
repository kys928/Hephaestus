"""Controller receipt verification and previous OOM custody; no provider calls."""
import json
from pathlib import Path
from copy import deepcopy
from types import SimpleNamespace
import pytest
from hephaestus.schemas.anvil_ctde import digest
from hephaestus.providers.runpod.execution import RunPodApiError
from hephaestus.providers.runpod.anvil_judge_diagnostic import (
    IDENTITY,SCHEMA,OOM_ACTIVATION,OOM_PLAN,OOM_POD,JUDGE_ADAPTER_SHA256,verify_envelope,execute_and_retain,verify_previous_oom,run_qualified_diagnostic,qualify_then_cleanup)
from hephaestus.llm.anvil_likelihood_diagnostics import PHASES,collect_sample,emit_sample

REF="sha256:"+"a"*64
POD="testpod123"
MEM=dict(allocated_bytes=10,reserved_bytes=20,peak_allocated_bytes=15,peak_reserved_bytes=25,
         free_bytes=95*1024**3,total_bytes=96*1024**3)
SAMPLE=dict(policy_ref=REF,sample_ref=REF,scenario_ref=REF,prefix_ref=REF,sample_seed=42,
            prompt_tokens=8,sample_tokens=2,old_logprob=-3.,tolerance=.1,finish="eos")

def fixture():
    rows=[];measures={}
    for phase in PHASES:
        grad=phase.endswith("checkpointed")
        rows.append(dict(phase=phase,status="started",memory=dict(MEM),terms=[],total=None,
                         backward_executed=False,finite_nonzero_grad=False))
        terms=[] if phase=="teacher_cache" else [-1.,-2.]
        total=-3. if terms else None
        rows.append(dict(phase=phase,status="completed",memory=dict(MEM),terms=terms,total=total,
                         backward_executed=grad,finite_nonzero_grad=grad))
        if terms:measures[phase]=dict(logprob=-3.,absolute_delta=0.,within_tolerance=True,
               grad_enabled=grad,requires_grad=grad,backward_executed=grad,finite_nonzero_grad=grad)
    result=dict(IDENTITY,**SAMPLE,pod_id=POD,vram_bytes=96*1024**3,adapter_sha256=JUDGE_ADAPTER_SHA256,
                parameter_count=100,peak_cuda_bytes=15,measurements=measures,
                activation_checkpoint_layers=2,teacher_cache_bytes=100,production_replay_qualified=True)
    return dict(schema=SCHEMA,status="completed",sample=dict(SAMPLE),phase_receipts=rows,result=result)

def test_controller_recomputes_complete_verdict():
    r=verify_envelope(fixture(),POD)
    assert r["production_replay_qualified"] and r["native_replay_qualified"]

@pytest.mark.parametrize("kind",["wrong_pod","sample","peak","terms","verdict","gradient","extra","adapter"])
def test_controller_rejects_tampered_result(kind):
    f=fixture()
    if kind=="wrong_pod":f["result"]["pod_id"]="otherpod"
    if kind=="sample":f["result"]["sample_ref"]="sha256:"+"b"*64
    if kind=="peak":f["result"]["peak_cuda_bytes"]=14
    if kind=="terms":f["phase_receipts"][1]["terms"]=[-3.]
    if kind=="verdict":f["result"]["production_replay_qualified"]=False
    if kind=="gradient":f["result"]["measurements"]["production_full_grad_checkpointed"]["finite_nonzero_grad"]=False
    if kind=="extra":f["result"]["untrusted"]="raw"
    if kind=="adapter":f["result"]["adapter_sha256"]="b"*64
    with pytest.raises((ValueError,PermissionError)):verify_envelope(f,POD)

def test_partial_is_retained_but_never_qualified():
    f=fixture();f.update(status="worker_failed",result=None,phase_receipts=f["phase_receipts"][:12],
                         failure={"step":"cuda_qualification","reason":"cuda_out_of_memory","returncode":1,
                                  "exception_type":"OutOfMemoryError","untrusted":"raw secret"})
    r=verify_envelope(f,POD)
    assert len(r["phase_receipts"])==12 and not r["production_replay_qualified"]
    assert r["failure"]["worker_exception"]=="OutOfMemoryError" and "untrusted" not in r["failure"]
    f["sample"]=None
    with pytest.raises(ValueError):verify_envelope(f,POD)

def test_sample_record_strict():
    records=[];emit_sample(SAMPLE,emit=lambda s,**kw:records.append(s))
    assert collect_sample(records[0])==SAMPLE
    with pytest.raises(ValueError):collect_sample("\n".join(records*2))

class Box:
    def __init__(self,intent,docs=None):self.intent=intent;self.docs=docs or {}
    def allocation_intent(self,ref):return self.intent
    def publish_message(self,name,doc):self.docs[name]=deepcopy(doc)
    def read_message(self,name):return self.docs[name]

def test_controller_retains_with_exact_intent_and_readback():
    scope={"test":"fixture"};plan=digest(scope);activation="a"*40
    box=Box(dict(activation=activation,plan_ref=plan,placement=scope))
    client=SimpleNamespace(execute=lambda name,raw:fixture())
    r=execute_and_retain(client,box,activation=activation,plan_ref=plan,pod_id=POD)
    assert box.docs["telemetry-000000"]==r and r["evidence"]["production_replay_qualified"]
    box.intent["activation"]="b"*40
    with pytest.raises(PermissionError):execute_and_retain(client,box,activation=activation,plan_ref=plan,pod_id=POD)

def test_previous_oom_requires_authentic_receipts_and_absence():
    root=Path(__file__).resolve().parents[1]
    f=json.loads((root/"docs/evidence/anvil-ctde-judge-probe-oom-20261210/frozen-result.json").read_bytes())
    t=f["controller"];w=f["watchdog"]
    box=Box(dict(activation=OOM_ACTIVATION,plan_ref=OOM_PLAN,placement=t["scope"],region="EU-CZ-1",rate="2.77"),
            {"terminal-request":t,"terminal-review":w})
    def absent(pod):
        assert pod==OOM_POD
        raise RunPodApiError("absent",status_code=404)
    verify_previous_oom(SimpleNamespace(get_pod=absent),box,f)
    with pytest.raises(PermissionError):verify_previous_oom(SimpleNamespace(get_pod=lambda _:{}),box,f)
    box.docs["terminal-review"]=dict(w,cleanup=False)
    with pytest.raises(PermissionError):verify_previous_oom(SimpleNamespace(get_pod=absent),box,f)

def test_post_allocation_orchestration_preserves_setup_and_custody_order():
    from datetime import datetime,timezone,timedelta
    events=[];scope={"test":"fixture"};plan=digest(scope);activation="a"*40
    box=Box(dict(activation=activation,plan_ref=plan,placement=scope))
    pins=dict(source_sha256="a"*64,lock_sha256="b"*64,setup_payload_sha256="c"*64)
    now=datetime.now(timezone.utc);deadline=now+timedelta(seconds=30)
    def setup(raw,deadline):
        events.append("setup");return pins
    def execute(name,raw):
        events.append("qualify");return fixture()
    client=SimpleNamespace(execute_setup=setup,execute=execute)
    result=qualify_then_cleanup(run=lambda:run_qualified_diagnostic(client,box,activation=activation,
        plan_ref=plan,pod_id=POD,expected_setup=pins,startup_deadline=now,deadline=deadline,
        read_provider=lambda:events.append("provider")),cleanup=lambda:events.append("cleanup") or True)
    assert events==["provider","setup","provider","qualify","cleanup"]
    assert client.deadline==deadline and result==box.docs["telemetry-000000"]

def test_failed_setup_never_qualifies_and_cleanup_is_mandatory():
    from datetime import datetime,timezone,timedelta
    events=[];scope={"test":"fixture"};plan=digest(scope);activation="a"*40
    box=Box(dict(activation=activation,plan_ref=plan,placement=scope))
    pins=dict(source_sha256="a"*64,lock_sha256="b"*64,setup_payload_sha256="c"*64)
    now=datetime.now(timezone.utc)
    client=SimpleNamespace(execute_setup=lambda *a,**k:{},execute=lambda *a:pytest.fail("unexpected qualification"))
    with pytest.raises(PermissionError,match="baked setup differs"):
        qualify_then_cleanup(run=lambda:run_qualified_diagnostic(client,box,activation=activation,
            plan_ref=plan,pod_id=POD,expected_setup=pins,startup_deadline=now,deadline=now+timedelta(seconds=30),
            read_provider=lambda:None),cleanup=lambda:events.append("cleanup") or True)
    assert events==["cleanup"] and not box.docs
    with pytest.raises(RuntimeError,match="cleanup not confirmed"):
        qualify_then_cleanup(run=lambda:{"qualified":True},cleanup=lambda:False)
