"""CPU-only qualification of bounded partial diagnostic receipts."""
import json
import pytest
from hephaestus.llm.anvil_likelihood_diagnostics import PHASES,PREFIX,collect_receipts,emit_phase

MEMORY=dict(allocated_bytes=10,reserved_bytes=20,peak_allocated_bytes=15,peak_reserved_bytes=25,free_bytes=70,total_bytes=100)

def line(phase,status,**kw):
    parts=[]
    emit_phase(phase,status,MEMORY,emit=lambda s,**_:parts.append(s),**kw)
    return parts[0]

def test_partial_worker_receipt_survives_failure():
    raw="\n".join([line(PHASES[0],"started"),line(PHASES[0],"completed",terms=[-1.,-2.],total=-3.),
                   line(PHASES[1],"started"),"OOM unrelated stderr"])
    rows=collect_receipts(raw)
    assert len(rows)==3 and rows[-1]["status"]=="started"
    assert rows[1]["terms"]==[-1.,-2.]

def test_receipts_reject_duplicate_and_unordered():
    s=line(PHASES[0],"started")
    for raw in (s+"\n"+s,line(PHASES[1],"started")):
        with pytest.raises(ValueError,match="order"):collect_receipts(raw)

def test_receipts_reject_nonfinite_and_bad_memory():
    with pytest.raises(ValueError):line(PHASES[0],"completed",terms=[float("nan")],total=-1.)
    with pytest.raises(ValueError):line(PHASES[0],"completed",terms=[-1.],total=-2.)
    r=json.loads(line(PHASES[0],"started").removeprefix(PREFIX))
    r["memory"]["reserved_bytes"]=0
    with pytest.raises(ValueError,match="inconsistent memory"):collect_receipts(PREFIX+json.dumps(r))

def test_production_receipt_before_native_and_no_unsafe_gradient():
    raw=[]
    for phase in PHASES:
        raw.append(line(phase,"started"))
        raw.append(line(phase,"completed",**({} if phase=="teacher_cache" else
            dict(terms=[-1.],total=-1.,backward=phase.endswith("checkpointed"),finite=phase.endswith("checkpointed")))))
    rows=collect_receipts("\n".join(raw))
    assert len(rows)==14
    assert rows[11]["phase"]=="production_full_grad_checkpointed"
    assert rows[11]["finite_nonzero_grad"]
    assert rows[13]["phase"]=="native_full_grad_checkpointed"

def test_no_grad_receipt_cannot_claim_backward():
    with pytest.raises(ValueError):line(PHASES[0],"completed",terms=[-1.],total=-1.,backward=True)
