import json
import pytest
from hephaestus.llm.anvil_judge_fp32_receipts import collect_fp32,validate_data,PREFIX,PROFILE_REF
M=dict(allocated_bytes=10,reserved_bytes=20,peak_allocated_bytes=10,peak_reserved_bytes=20,free_bytes=80,total_bytes=100)
def test_partial_and_order():
    line=PREFIX+json.dumps(dict(phase="rollout",status="started",memory=M,seconds=None,data=None))
    assert len(collect_fp32(line))==1
    with pytest.raises(ValueError):collect_fp32(line+"\n"+line)
def test_joint_rejection_cannot_claim_backward():
    d=dict(profile_ref=PROFILE_REF,checkpoint_layers=32,likelihoods=[dict(tokens=31,absolute_delta=.3,tolerance=.1,within_tolerance=False,backward_executed=False)],cooperative_gradient=None,preservation_gradient=None,qualified=False,optimizer_steps=0)
    validate_data("joint_backward",d)
    d["likelihoods"][0]["backward_executed"]=True
    with pytest.raises(ValueError):validate_data("joint_backward",d)
def test_six_samples_no_duplicate():
    samples=[]
    for i in range(6):
        samples.append(dict(scenario_ref="sha256:"+str(i//3)*64,prefix_ref="sha256:"+"a"*64,seed=i%3,
                            sample_ref="sha256:"+str(i)*64,prompt_tokens=272,tokens=31,finish="eos",old_logprob=-2.,profile_ref=PROFILE_REF))
    d=dict(samples=samples,cap=384);validate_data("rollout",d)
    samples[1]=samples[0].copy()
    with pytest.raises(ValueError):validate_data("rollout",d)
