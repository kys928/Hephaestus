"""Inactive V4 integration gates, no provider or paid action."""
import ast,runpy
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import pytest
ROOT=Path(__file__).resolve().parents[1]
C=runpy.run_path(str(ROOT/"docs/operations/anvil-ctde-judge-fp32.py"))
def test_unqualified_image_cannot_launch():
    assert not C["APPROVAL"].exists() and not (ROOT/".github/workflows"/C["WORKFLOW"]).exists()
    if C["IMAGE_RUN"]==0:
        with pytest.raises(PermissionError,match="not pinned"):C["require_image_source"]()
    with pytest.raises(FileNotFoundError):C["require_source"]()
    ast.parse(C["WORKER"])
    assert C["SCOPE"]["optimizer_steps"]==0 and C["SCOPE"]["production_qualification"] is False
def test_fenced_gateway_blocks_before_network():
    cls=C["FencedGateway"];obj=object.__new__(cls)
    def denied():raise PermissionError("stale")
    obj.fence=SimpleNamespace(assert_live=denied)
    with patch.object(cls.__bases__[0],"request") as network:
        with pytest.raises(RuntimeError,match="liveness"):obj.request("/execute/qualify",b"{}")
        network.assert_not_called()
def test_roster_is_fixed():
    r=C["expected_roster"]()
    assert len(r)==6 and len(set(r))==6 and len({x[0] for x in r})==2
def test_partial_is_not_qualification():
    e=C["verify_fp32"](dict(schema="anvil.judge-fp32-envelope.v1",status="timeout",phase_receipts=[],result=None),"pod123")
    assert not e["joint_backward_passed"] and not e["long_trajectory_covered"] and not e["production_qualified"]

def test_exact_pinned_scope():
    assert C["IMAGE_RUN"]==48655824352
    assert C["SCOPE"]["image_source"]=="90141754c5e1ac1574406d59ba9ea6b3b253e05d"
    assert C["SCOPE"]["natural_sample_count"]==6 and C["SCOPE"]["teacher_rows"]==4
    assert C["SCOPE"]["minimum_long_sample"]==64 and C["SCOPE"]["natural_token_cap"]==384
    assert C["SCOPE"]["maximum_usd"]=="0.70" and C["SCOPE"]["lease_seconds"]==900

def test_independent_review_rejects_empty_preallocation_receipt(monkeypatch):
    cls=C["WatchdogFence"]
    from datetime import datetime,timezone,timedelta
    clock=datetime.now(timezone.utc)
    row=dict(activation="a"*40,plan_ref="sha256:"+"b"*64,cleanup=True,known=[],closed=True,fault=None,observed_live=False)
    box=SimpleNamespace(read_message=lambda _:row)
    fence=SimpleNamespace(activation=row["activation"],plan=row["plan_ref"])
    with pytest.raises(PermissionError):
        C["independent_review"](box,fence,{"pod123"},"acknowledged",clock+timedelta(seconds=30))
