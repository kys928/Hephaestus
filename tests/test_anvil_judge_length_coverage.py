import json
from collections import Counter
import pytest
from hephaestus.schemas.anvil_ctde import TRAIN_FAMILIES, MODES, digest
from hephaestus.research.anvil_judge_length_coverage import (
    DESIGN, DESIGN_REF, V5_EXCLUDED, V5_SEEDS, opportunities, select_specs,
    prepare, manifest, coverage_verdict,
)

@pytest.fixture(scope="module")
def roster(): return opportunities()

def test_strata_and_no_prior_reuse(roster):
    specs=select_specs()
    assert len(specs)==12
    assert {s.split for s in specs}=={"train"}
    assert {(s.family,s.mode) for s in specs}=={(f,m) for f in TRAIN_FAMILIES for m in MODES}
    assert Counter(len(s.faults) for s in specs)=={0:3,1:3,2:3,3:3}
    assert not {s.identity for s in specs}&V5_EXCLUDED
    assert len(roster)==24 and len({r.seed for r in roster})==24
    assert not {r.seed for r in roster}&V5_SEEDS

def test_real_review_context_not_fabricated(roster):
    for entry, review in zip(roster[::2],roster[1::2],strict=True):
        assert entry.spec==review.spec and entry.phase=="entry" and review.phase=="review"
        assert entry.observation["turn"]==0 and review.observation["turn"]==5
        assert review.receipt["sandbox_experiments"]==1
        assert review.receipt["sandbox_optimizer_updates"]>0
        assert review.receipt["scripted_actor_credit"] is False
        assert review.receipt["scripted_model_tokens"]==0
        history=review.observation["public_history"]
        assert [x["role"] for x in history]==["judge","diagnosis","planner","controller","runtime","evaluator"]
        assert history[4]["option"]=="experiment_result"
        assert "reported_metrics" in history[4]
        assert review.observation["allowed_options"]==["record_result","challenge_result","finish","stop_unresolved"] or tuple(review.observation["allowed_options"])==("record_result","challenge_result","finish","stop_unresolved")
        assert not {"seed","faults","critic","spec","independent_nll","independent_accuracy"}&set(review.observation)
        assert len(json.dumps(review.observation))>len(json.dumps(entry.observation))

def test_deterministic_manifest(roster):
    m=manifest(roster)
    assert m==manifest(opportunities())
    assert m["design_ref"]==DESIGN_REF==digest(DESIGN)
    assert all(r["observation_bytes"]>0 for r in m["rows"])
    assert "observation" not in m["rows"][0]

def sample_rows(roster):
    return [dict(scenario_ref=r.spec.identity,prefix_ref=r.prefix_ref,seed=r.seed,
                 sample_ref=digest([r.prefix_ref,r.seed]),tokens=42,finish="eos") for r in roster]

def test_no_coverage_from_cap_or_invalid(roster):
    s=sample_rows(roster)
    assert not coverage_verdict(s,roster)["coverage_passed"]
    s[-1].update(tokens=384,finish="length")
    s[-2].update(tokens=70,finish="invalid")
    assert not coverage_verdict(s,roster)["coverage_passed"]
    s[-3].update(tokens=64,finish="eos")
    out=coverage_verdict(s,roster)
    assert out["coverage_passed"] and out["samples"]==24 and out["longest_valid_natural_eos"]==64
    assert not out["production_qualified"]

def test_no_early_stop_reordering_or_replacement(roster):
    s=sample_rows(roster)
    s[0]["tokens"]=64
    with pytest.raises(ValueError): coverage_verdict(s[:1],roster)
    with pytest.raises(PermissionError): coverage_verdict(s[::-1],roster)
    s[-1]["seed"]=s[0]["seed"]
    with pytest.raises(PermissionError): coverage_verdict(s,roster)

def test_reject_nontraining():
    from dataclasses import replace
    s=select_specs()[0]
    with pytest.raises(PermissionError):
        prepare(replace(s,split="protected_in_domain"),"entry")
