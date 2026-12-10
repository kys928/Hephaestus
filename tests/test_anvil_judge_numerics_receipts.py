import json
import pytest
from hephaestus.llm.anvil_judge_numerics_receipts import collect_numerics,PREFIX,validate_data
M=dict(allocated_bytes=10,reserved_bytes=20,peak_allocated_bytes=10,peak_reserved_bytes=20,free_bytes=80,total_bytes=100)
def row(phase="original",status="started",data=None,seconds=None):
    return PREFIX+json.dumps(dict(phase=phase,status=status,memory=M,seconds=seconds,data=data))
def test_partial_and_order():
    assert len(collect_numerics(row()))==1
    with pytest.raises(ValueError):collect_numerics(row()+"\n"+row())
def test_original_arithmetic():
    d=dict(cached_terms=[-1.],full_terms=[-1.2],cached_total=-1.,full_total=-1.2,absolute_delta=.2,
        attention="sdpa",tf32_matmul=False,tf32_cudnn=True,matmul_precision="highest")
    assert len(collect_numerics(row()+"\n"+row(status="completed",data=d,seconds=1.)))==2
    d["absolute_delta"]=0.
    with pytest.raises(ValueError):validate_data("original",d)
def test_candidate_rejects_bad_verdict():
    d=dict(mode="prefix",precision="bf16",attention="eager",tokens=31,sample_ref="sha256:"+"a"*64,
        sampled_total=-2.,replay_total=-2.3,absolute_delta=.3,tolerance=.1,within_tolerance=True,
        backward_executed=True,finite_nonzero_grad=True,gradient_tensor_count=5,checkpoint_layers=0)
    with pytest.raises(ValueError):validate_data("fresh_candidate",d)
