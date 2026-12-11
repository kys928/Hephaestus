"""V6 frozen roster, partial evidence and full joint receipt tests. CPU only."""
import json
from pathlib import Path
import ast
import pytest
from hephaestus.schemas.anvil_ctde import digest
from hephaestus.research.anvil_judge_length_coverage import FROZEN_ROSTER_REF,manifest,coverage_verdict
from hephaestus.llm.anvil_judge_length_receipts import (
    roster, collect_length, verify_receipt_rows, validate_data, PREFIX,SAMPLE_PREFIX,PROFILE_REF,
)
ROOT=Path(__file__).resolve().parents[1]
M=dict(allocated_bytes=10,reserved_bytes=20,peak_allocated_bytes=10,peak_reserved_bytes=20,free_bytes=80,total_bytes=100)
def samples():
    return [dict(scenario_ref=r.spec.identity,prefix_ref=r.prefix_ref,seed=r.seed,
                 sample_ref=digest([r.prefix_ref,r.seed]),prompt_tokens=350,tokens=42,
                 finish="eos",old_logprob=-2.,profile_ref=PROFILE_REF) for r in roster()]
def phase(name,status,data=None):
    return dict(phase=name,status=status,memory=M,seconds=1. if status=="completed" else None,data=data)
def rollout(s):
    return dict(samples=s,cap=384,roster_ref=FROZEN_ROSTER_REF,coverage=coverage_verdict(s,roster()))
def test_exact_cpu_frozen_manifest():
    m=json.loads((ROOT/"docs/evidence/anvil-judge-length-coverage-20261211/frozen-roster.json").read_bytes())
    assert digest(m)==FROZEN_ROSTER_REF
    assert manifest(roster())==m
def test_worker_baked_roster_and_ast():
    path=ROOT/"docs/operations/anvil-ctde-judge-length-worker.py"
    if not path.is_file():pytest.skip("worker supplied separately to baked runtime")
    ast.parse(path.read_bytes())
def test_partial_samples_retained():
    s=samples()[:3];p=[phase("rollout","started")]
    out=verify_receipt_rows(p,s)
    assert out==dict(phase_receipts=p,sample_receipts=s)
    with pytest.raises(ValueError):verify_receipt_rows([],s)
    with pytest.raises(PermissionError):verify_receipt_rows(p,s[::-1])
def test_complete_roster_including_invalid_and_cap():
    s=samples();s[0].update(tokens=384,finish="length");s[1].update(tokens=70,finish="invalid")
    d=rollout(s);p=[phase("rollout","started"),phase("rollout","completed",d)]
    assert not d["coverage"]["coverage_passed"]
    assert verify_receipt_rows(p,s)["sample_receipts"]==s
    s2=[dict(r) for r in s];s2[-1].update(tokens=64,finish="eos")
    assert rollout(s2)["coverage"]["coverage_passed"]
    with pytest.raises(ValueError):verify_receipt_rows(p,s[:-1])
    with pytest.raises(ValueError):verify_receipt_rows(p,s2)
def test_forged_coverage_rejected():
    d=rollout(samples());d["coverage"]["coverage_passed"]=True
    with pytest.raises(ValueError):validate_data("rollout",d)
def test_joint_requires_24_and_exact_tolerance():
    def g():return dict(trainable_tensors=194,gradient_tensors=194,finite=True,nonzero=True,norm=1.)
    data=dict(profile_ref=PROFILE_REF,checkpoint_layers=32,likelihoods=[dict(tokens=42,absolute_delta=.00004,tolerance=.1,within_tolerance=True,backward_executed=True) for _ in range(24)],
              cooperative_gradient=g(),preservation_gradient=dict(rows=[dict(nll=.5,kl=.001) for _ in range(4)],
              incoming_gradient=dict(tensors=776,finite=True,nonzero=True),accumulated_gradient=g()),qualified=True,optimizer_steps=0)
    validate_data("joint_backward",data)
    data["likelihoods"].pop()
    with pytest.raises(ValueError):validate_data("joint_backward",data)
    data["likelihoods"].append(dict(tokens=42,absolute_delta=.2,tolerance=.1,within_tolerance=True,backward_executed=True))
    with pytest.raises(ValueError):validate_data("joint_backward",data)

def test_exact_frozen_inputs_are_host_independent(monkeypatch):
    from hephaestus.research import anvil_judge_length_coverage as c
    def forbidden(*args,**kwargs):raise AssertionError("runtime must not regenerate floating-point sandbox state")
    monkeypatch.setattr(c,"opportunities",forbidden)
    monkeypatch.setattr(c,"prepare",forbidden)
    assert digest(manifest(c.frozen_opportunities()))==FROZEN_ROSTER_REF

def test_frozen_inputs_reject_tampering_and_preserve_integer_seeds():
    from hephaestus.research.anvil_judge_length_coverage import load_frozen_inputs,FROZEN_INPUTS_REF
    from hephaestus.research.anvil_judge_length_frozen_inputs import FROZEN_INPUTS_JSON
    doc=json.loads(FROZEN_INPUTS_JSON)
    assert digest(doc)==FROZEN_INPUTS_REF
    assert all(type(r["seed"]) is int for r in doc["rows"])
    assert [r.seed for r in load_frozen_inputs(FROZEN_INPUTS_JSON)]==[r["seed"] for r in doc["rows"]]
    doc["rows"][0]["observation"]["objective"]+=" changed"
    with pytest.raises(PermissionError,match="digest differs"):load_frozen_inputs(json.dumps(doc))
