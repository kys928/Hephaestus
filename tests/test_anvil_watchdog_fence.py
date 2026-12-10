from datetime import datetime,timezone,timedelta
from decimal import Decimal
from types import SimpleNamespace
import pytest
from hephaestus.providers.runpod.anvil_watchdog_fence import WatchdogFence,watch_until_closed
from hephaestus.providers.runpod.execution import RunPodApiError

class Box:
    def __init__(self):self.rows={};self.intent=None
    def read_message(self,name):
        if name not in self.rows:raise FileNotFoundError(name)
        return self.rows[name]
    def publish_message(self,name,value):
        if name in self.rows and self.rows[name]!=value:raise PermissionError("overwrite")
        self.rows[name]=value
    def allocation_intent(self,plan):return self.intent
    def consume_allocation(self,plan,doc):
        if self.intent is not None:raise PermissionError("consumed")
        self.intent=doc

class Clock:
    def __init__(self):self.t=datetime(2026,12,10,tzinfo=timezone.utc)
    def now(self):return self.t
    def sleep(self,s):self.t+=timedelta(seconds=s)

def fixture():
    c=Clock();b=Box();scope=dict(regions=["EU-CZ-1"],maximum_rate_usd="2.80")
    f=WatchdogFence(b,"a"*40,scope,c.now()+timedelta(seconds=60),now=c.now,pause=c.sleep)
    return c,b,f

def intent(f,r):
    return dict(activation=f.activation,plan_ref=f.plan,placement=f.scope,region=r["region"],rate=r["rate"],deadline=r["deadline"])

def test_no_allocation_without_live_grant():
    c,b,f=fixture();r=f.request("EU-CZ-1",Decimal("2.77"));calls=[]
    with pytest.raises(PermissionError):f.allocate_once(r,intent=intent(f,r),check_job=lambda:None,create=lambda:calls.append(1))
    assert not calls and b.intent is None

def test_expired_heartbeat_fails_closed_even_with_grant():
    c,b,f=fixture();r=f.request("EU-CZ-1","2.77");f.heartbeat();f.grant(r,provider_empty=True);c.sleep(16)
    with pytest.raises(PermissionError):f.assert_granted(r)

def test_watchdog_exit_after_grant_blocks_create():
    c,b,f=fixture();r=f.request("EU-CZ-1","2.77");f.heartbeat();f.grant(r,provider_empty=True)
    calls=[];checks=[]
    def check():
        checks.append(1)
        if len(checks)==2:raise PermissionError("watchdog exited")
    with pytest.raises(PermissionError):f.allocate_once(r,intent=intent(f,r),check_job=check,create=lambda:calls.append(1))
    assert b.intent is not None and not calls

def test_grant_expiry_during_consumption_blocks_create():
    c,b,f=fixture();r=f.request("EU-CZ-1","2.77");f.heartbeat();f.grant(r,provider_empty=True)
    old=b.consume_allocation
    def consume(*args):old(*args);c.sleep(21)
    b.consume_allocation=consume
    with pytest.raises(PermissionError):f.allocate_once(r,intent=intent(f,r),check_job=lambda:None,create=lambda:pytest.fail("POST"))
    assert b.intent is not None

def test_one_post_only():
    c,b,f=fixture();r=f.request("EU-CZ-1","2.77");f.heartbeat();f.grant(r,provider_empty=True);calls=[]
    assert f.allocate_once(r,intent=intent(f,r),check_job=lambda:None,create=lambda:(calls.append(1) or "pod"))=="pod"
    with pytest.raises(PermissionError):f.allocate_once(r,intent=intent(f,r),check_job=lambda:None,create=lambda:calls.append(2))
    assert calls==[1]

def test_precreate_503_does_not_close_watchdog():
    c,b,f=fixture();r=f.request("EU-CZ-1","2.77");events=[];calls=[]
    class Identity:
        def _known_live(self,p,k):
            calls.append(c.now())
            if len(calls)==1:raise RunPodApiError("unavailable",status_code=503)
            if len(calls)==3:
                b.intent=intent(f,r);k.add("pod123");return [{"id":"pod123"}]
            if len(calls)==4:
                b.publish_message("terminal-request",dict(activation=f.activation,plan_ref=f.plan,known=["pod123"],cleanup=True,create_state="acknowledged"))
            return []
        def cleanup(self,p,known_ids,pause):
            assert known_ids=={"pod123"};return True
    out=watch_until_closed(f,Identity(),None,check_placement=lambda *_:None,cleanup_deadline=f.deadline+timedelta(seconds=30),log=lambda **x:events.append(x))
    assert out["cleanup"] and out["observed_live"] and out["known"]==["pod123"]
    assert events[0]["status"]==503 and len(calls)==4

def test_ambiguous_post_not_early_closed():
    c,b,f=fixture();r=f.request("EU-CZ-1","2.77");b.intent=intent(f,r)
    b.publish_message("terminal-request",dict(activation=f.activation,plan_ref=f.plan,known=[],cleanup=True,create_state="attempted"))
    class Identity:
        def _known_live(self,p,k):return []
        def cleanup(self,p,known_ids,pause):
            assert c.now()>=f.deadline;return True
    out=watch_until_closed(f,Identity(),None,check_placement=lambda *_:None,cleanup_deadline=f.deadline+timedelta(seconds=30))
    assert not out["cleanup"] and not out["closed"]
