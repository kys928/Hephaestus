"""Generic admission policy and deterministic controller contract tests."""
import hashlib
import json
import math
import time

MAX_AGE = 300  # Explicit engineering test setting; not a signed research policy.
STALL_SECONDS = 30

def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()

def gate(receipt, expected, now, max_age=MAX_AGE):
    if not isinstance(receipt, dict):
        raise ValueError("missing receipt")
    if type(max_age) not in (int,float) or not math.isfinite(max_age) or not 0 < max_age <= 86400:
        raise ValueError("invalid freshness limit")
    for key, value in expected.items():
        if receipt.get(key) != value:
            raise ValueError("receipt mismatch")
    epoch=receipt.get("verified_at_epoch")
    if type(epoch) not in (int,float) or not math.isfinite(epoch) or not 0 <= now-epoch <= max_age:
        raise ValueError("stale or future receipt")
    return True

def progress_state(now, deadline, last_progress):
    if now >= deadline:
        return "deadline"
    if now-last_progress >= STALL_SECONDS:
        return "stall"
    return "running"

def admit_then_allocate(receipt, expected, now, allocate):
    gate(receipt, expected, now)
    return allocate()

def cleanup(delete, list_owned, attempts=4, pause=time.sleep):
    for _ in range(attempts):
        try:
            for pod in list_owned(): delete(pod)
            if not list_owned(): return True
        except Exception:
            pass
        pause(5)
    return False

def self_test():
    from copy import deepcopy
    expected={"schema":1,"status":"verified","volume_id":"fixture","publication_id":"fixture-run",
              "manifest_sha256":"a"*64,"artifact_count":3,"cleanup_verified":True}
    receipt=dict(expected,verified_at_epoch=1000)
    calls=[]
    def allocate():calls.append("allocate");return "pod"
    assert admit_then_allocate(receipt,expected,1010,allocate)=="pod"
    cases=[None,{},dict(receipt,status="running"),dict(receipt,artifact_count=2),
           dict(receipt,volume_id="other"),dict(receipt,publication_id="other"),
           dict(receipt,manifest_sha256="b"*64),dict(receipt,cleanup_verified=False),
           dict(receipt,verified_at_epoch=699),dict(receipt,verified_at_epoch=1011),
           dict(receipt,verified_at_epoch=float("nan")),dict(receipt,verified_at_epoch=True)]
    for case in cases:
        try: admit_then_allocate(case,expected,1010,allocate)
        except ValueError:pass
        else:raise AssertionError("invalid admission accepted")
    assert calls==["allocate"]
    assert progress_state(29,100,0)=="running"
    assert progress_state(30,100,0)=="stall"
    assert progress_state(100,100,99)=="deadline"
    owned=["fixture"];deleted=[]
    def delete(p):deleted.append(p);owned.remove(p)
    assert cleanup(delete,lambda:list(owned),pause=lambda _:None)
    assert deleted==["fixture"]
    assert not cleanup(lambda _:None,lambda:["fixture"],pause=lambda _:None)
    assert cleanup(lambda _:None,lambda:[],pause=lambda _:None)
    print("CONTROLLER_FIXTURES_PASSED=19")

if __name__=="__main__":
    self_test()
