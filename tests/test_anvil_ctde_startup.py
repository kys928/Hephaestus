"""Startup regression tests: the 98-minute silent setup failure must not recur."""
from datetime import datetime,timedelta,timezone
from pathlib import Path
from types import SimpleNamespace
import pytest
from hephaestus.providers.runpod import anvil_live_transport as transport
from hephaestus.providers.runpod.anvil_ctde_sequential_lease import dedicated_image,STARTUP_SECONDS,SequentialPodIdentity

ROOT=Path(__file__).resolve().parents[1]
def fake_clock(monkeypatch):
    base=datetime(2026,12,8,tzinfo=timezone.utc)
    clock=[0]
    class Clock:
        @staticmethod
        def now(tz):return base+timedelta(seconds=clock[0])
    monkeypatch.setattr(transport,"datetime",Clock)
    monkeypatch.setattr(transport,"monotonic",lambda:clock[0])
    monkeypatch.setattr(transport,"sleep",lambda s:clock.__setitem__(0,clock[0]+s))
    return base,clock

def test_ambiguous_setup_post_aborts_without_retry(monkeypatch):
    base,clock=fake_clock(monkeypatch)
    client=transport.AnvilGatewayClient("testpod","a"*64,base+timedelta(hours=2))
    calls=[]
    def request(path,raw=None):
        calls.append((path,raw))
        if raw is not None:raise TimeoutError("simulated lost upload")
        return {"status":"not_started"}
    monkeypatch.setattr(client,"request",request)
    with pytest.raises(TimeoutError,match="no progress"):client.execute_setup(b"{}",deadline=base+timedelta(seconds=300))
    assert clock[0]==60 and sum(raw is not None for _,raw in calls)==1
    assert client.deadline==base+timedelta(hours=2)

def test_running_without_new_milestones_is_not_progress(monkeypatch):
    base,clock=fake_clock(monkeypatch)
    client=transport.AnvilGatewayClient("testpod","a"*64,base+timedelta(hours=2))
    def request(path,raw=None):
        return {"status":"consumed"} if raw is not None else {"status":"running","progress":1}
    monkeypatch.setattr(client,"request",request)
    with pytest.raises(TimeoutError,match="no progress"):client.execute_setup(b"{}",deadline=base+timedelta(seconds=300))
    assert clock[0]==60

def test_progress_does_not_extend_hard_deadline(monkeypatch):
    base,clock=fake_clock(monkeypatch)
    client=transport.AnvilGatewayClient("testpod","a"*64,base+timedelta(hours=2))
    def request(path,raw=None):
        return {"status":"consumed"} if raw is not None else {"status":"running","progress":min(4,clock[0]//59)}
    monkeypatch.setattr(client,"request",request)
    with pytest.raises(TimeoutError,match="deadline"):client.execute_setup(b"{}",deadline=base+timedelta(seconds=250))
    assert clock[0]==250

def test_baked_setup_completes_and_restores_mission_deadline(monkeypatch):
    base,clock=fake_clock(monkeypatch)
    mission=base+timedelta(hours=2)
    client=transport.AnvilGatewayClient("testpod","a"*64,mission)
    receipt={"verified":True}
    def request(path,raw=None):
        if raw is not None:assert raw==b"{}";return {"status":"consumed"}
        if clock[0]>=3:return {"status":"complete","result":receipt}
        return {"status":"running","progress":clock[0]}
    monkeypatch.setattr(client,"request",request)
    assert client.execute_setup(b"{}",deadline=base+timedelta(seconds=300))==receipt
    assert clock[0]==3 and client.deadline==mission

def test_independent_watchdog_rejects_late_or_wrong_receipt(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/"scripts"))
    import anvil_ctde_sequential_control as control
    identity=SequentialPodIdentity("a"*40)
    plan="sha256:"+"b"*64
    image="ghcr.io/kys928/hephaestus-anvil-runtime@sha256:"+"c"*64
    assert dedicated_image(image) and not dedicated_image("ghcr.io/kys928/hephaestus-anvil-runtime:latest")
    base=datetime(2026,12,8,tzinfo=timezone.utc);end=base+timedelta(seconds=STARTUP_SECONDS)
    intent={"startup_started":base.isoformat(),"startup_deadline":end.isoformat(),"setup_payload_sha256":"d"*64}
    args=dict(identity=identity,plan=plan,image=image,known={"testpod"})
    assert not control.startup_expired(intent,None,at=base,**args)
    assert control.startup_expired(intent,None,at=end,**args)
    ready={"activation":identity.marker,"plan_ref":plan,"pod_id":"testpod","image":image,
        "setup_payload_sha256":"d"*64,"verified_at":(base+timedelta(seconds=12)).isoformat()}
    assert not control.startup_expired(intent,ready,at=end,**args)
    for bad in (dict(ready,verified_at=end.isoformat()),dict(ready,pod_id="other"),dict(ready,image="latest")):
        with pytest.raises(PermissionError):control.startup_expired(intent,bad,at=end,**args)
