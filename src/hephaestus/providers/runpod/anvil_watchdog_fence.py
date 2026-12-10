"""One-shot allocation fence with durable independent watchdog acknowledgement.

Single controller owns request/consumption/terminal-request; independent
watchdog owns grant, heartbeat, abort and terminal-review. A fresh grant is
not a provider-side atomic lease: ambiguity is handled by continued discovery
and fail-closed controller checks. Never retry a create.
"""
from datetime import datetime,timezone,timedelta
from decimal import Decimal
import re
from time import sleep
from urllib.error import URLError
from hephaestus.schemas.anvil_ctde import digest
from hephaestus.providers.runpod.execution import RunPodApiError

BUCKET_SECONDS=5
FRESH_SECONDS=15
GRANT_SECONDS=20
POLL_SECONDS=2

def utcnow():return datetime.now(timezone.utc)

def optional(box,name):
    try:return box.read_message(name)
    except FileNotFoundError:return None

def transient(exc):
    return isinstance(exc,(URLError,TimeoutError,OSError)) or (
        isinstance(exc,RunPodApiError) and (exc.status_code is None or exc.status_code==429 or 500<=exc.status_code<=599))

class WatchdogFence:
    def __init__(self,box,activation,scope,deadline,*,now=utcnow,pause=sleep):
        if not re.fullmatch(r"[a-f0-9]{40}",activation) or deadline.tzinfo is None:
            raise ValueError("invalid watchdog identity/deadline")
        self.box=box;self.activation=activation;self.scope=scope;self.plan=digest(scope)
        self.deadline=deadline;self.now=now;self.pause=pause
    def _identity(self,kind):
        return dict(schema="anvil.watchdog-"+kind+".v1",activation=self.activation,plan_ref=self.plan)
    def _bucket(self):
        return int(self.now().timestamp())//BUCKET_SECONDS
    def heartbeat(self):
        # Called ONLY after authenticated provider discovery succeeds.
        if self.now()>=self.deadline:raise TimeoutError("watchdog deadline")
        b=self._bucket()
        self.box.publish_message(f"watchdog-heartbeat-{b:010d}",dict(self._identity("heartbeat"),bucket=b))
    def abort(self,reason):
        if reason not in ("placement","custody","deadline","watchdog_error"):raise ValueError("abort reason")
        # Only first abort wins; never overwrite the existing message.
        if optional(self.box,"watchdog-abort") is None:
            self.box.publish_message("watchdog-abort",dict(self._identity("abort"),reason=reason))
    def _open(self):
        if self.now()>=self.deadline or optional(self.box,"watchdog-abort") is not None or optional(self.box,"terminal-review") is not None:
            raise PermissionError("watchdog lease closed")
    def assert_live(self):
        self._open()
        b=self._bucket()
        # A bucket timestamp is a conservative lower bound on observation time.
        for i in range(b,b-FRESH_SECONDS//BUCKET_SECONDS-1,-1):
            if self.now().timestamp()-i*BUCKET_SECONDS>FRESH_SECONDS:continue
            row=optional(self.box,f"watchdog-heartbeat-{i:010d}")
            if row is not None:
                if row!=dict(self._identity("heartbeat"),bucket=i):raise PermissionError("heartbeat identity differs")
                self._open()
                return
        raise PermissionError("independent watchdog heartbeat stale or missing")
    def request(self,region,rate):
        self._open()
        if region not in self.scope["regions"] or not 0<Decimal(rate)<=Decimal(self.scope["maximum_rate_usd"]):
            raise PermissionError("request outside approved placement")
        row=dict(self._identity("create-request"),region=region,rate=str(rate),deadline=self.deadline.isoformat())
        self.box.publish_message("watchdog-create-request",row)
        return row
    def grant(self,request,*,provider_empty):
        self._open()
        if request is None or not provider_empty:raise PermissionError("cannot grant without authenticated absence")
        expected=self._identity("create-request")
        if set(request)!=set(expected)|{"region","rate","deadline"} or any(request[k]!=v for k,v in expected.items()):
            raise PermissionError("request identity differs")
        if request["region"] not in self.scope["regions"] or not 0<Decimal(request["rate"])<=Decimal(self.scope["maximum_rate_usd"]) or request["deadline"]!=self.deadline.isoformat():
            raise PermissionError("request placement differs")
        if self.box.allocation_intent(self.plan) is not None:raise PermissionError("allocation already consumed")
        if optional(self.box,"watchdog-create-grant") is not None:raise PermissionError("grant already issued")
        at=self.now()
        row=dict(self._identity("create-grant"),request_ref=digest(request),issued_at=at.isoformat(),
                 expires_at=min(self.deadline,at+timedelta(seconds=GRANT_SECONDS)).isoformat())
        self.box.publish_message("watchdog-create-grant",row)
        return row
    def assert_granted(self,request):
        self.assert_live()
        row=optional(self.box,"watchdog-create-grant")
        expected=self._identity("create-grant")
        if not isinstance(row,dict) or set(row)!=set(expected)|{"request_ref","issued_at","expires_at"} or any(row[k]!=v for k,v in expected.items()) or row["request_ref"]!=digest(request):
            raise PermissionError("missing or differing create grant")
        issued=datetime.fromisoformat(row["issued_at"]);expires=datetime.fromisoformat(row["expires_at"])
        if not issued<=self.now()<expires<=min(self.deadline,issued+timedelta(seconds=GRANT_SECONDS)):
            raise PermissionError("expired create grant")
        self._open()
    def wait_grant(self,request,*,seconds=30):
        until=min(self.deadline,self.now()+timedelta(seconds=seconds))
        while self.now()<until:
            self._open()
            if optional(self.box,"watchdog-create-grant") is not None:
                self.assert_granted(request);return
            self.pause(POLL_SECONDS)
        raise TimeoutError("independent create grant unavailable")
    def allocate_once(self,request,*,intent,check_job,create):
        # Recheck after durable consumption: a delayed S3 write must not carry
        # an expired grant into POST. A consumed but unsubmitted intent remains
        # consumed and is reconciled, never reused.
        self.assert_granted(request);check_job()
        if intent["activation"]!=self.activation or intent["plan_ref"]!=self.plan or intent["placement"]!=self.scope or any(intent[k]!=request[k] for k in ("region","rate","deadline")):
            raise PermissionError("allocation intent differs from grant")
        self.box.consume_allocation(self.plan,intent)
        check_job();self.assert_granted(request)
        return create()

def watch_until_closed(fence,identity,provider,*,check_placement,cleanup_deadline,log=lambda **_:None):
    """Continue through transient provider read failures, including before create.

    An empty list before creation is not terminal. Ambiguous submissions
    remain under observation until the hard cleanup boundary. No successful
    review is emitted without authenticated absence and a matching closure.
    """
    if cleanup_deadline<=fence.deadline:raise ValueError("cleanup reserve required")
    known=set();errors=0;observed=False;terminal=None;fault=None
    while fence.now()<fence.deadline:
        try:
            request=optional(fence.box,"watchdog-create-request")
            intent=fence.box.allocation_intent(fence.plan)
            rows=identity._known_live(provider,known)
            errors=0
            if rows:
                observed=True
                if len(rows)!=1 or not intent or intent["activation"]!=fence.activation or intent["placement"]!=fence.scope or intent["plan_ref"]!=fence.plan:
                    raise PermissionError("unexpected live placement")
                check_placement(rows[0],intent)
            if fault is None:
                fence.heartbeat()
                if request is not None and intent is None and not rows and optional(fence.box,"watchdog-create-grant") is None:
                    fence.grant(request,provider_empty=True)
            terminal=optional(fence.box,"terminal-request")
            if terminal is not None:
                if terminal.get("activation")!=fence.activation or terminal.get("plan_ref")!=fence.plan or type(terminal.get("known")) is not list:
                    raise PermissionError("terminal identity differs")
                for pid in terminal["known"]:
                    if not re.fullmatch(r"[A-Za-z0-9]{4,40}",pid):raise PermissionError("terminal pod identity")
                    known.add(pid)
                state=terminal.get("create_state")
                if state=="not_submitted" and not rows and not known:
                    break
                if state=="acknowledged" and terminal.get("cleanup") is True and known and not rows:
                    break
                # Ambiguous POST / no terminal: keep watching, even if list empty.
            if fault is not None and rows:
                identity.cleanup(provider,known_ids=known,pause=fence.pause)
        except Exception as exc:
            if transient(exc):
                errors+=1
                log(event="transient_provider_read",count=errors,status=getattr(exc,"status_code",None))
            else:
                fault=type(exc).__name__
                try:fence.abort("custody" if isinstance(exc,PermissionError) else "watchdog_error")
                except Exception:pass
                log(event="watchdog_fault",kind=fault)
        fence.pause(POLL_SECONDS)
    clean=False
    try:
        # Prevent any new create after we stop granting; if mailbox unavailable
        # no new heartbeat exists and the short-lived grant expires.
        if terminal is None or terminal.get("create_state")=="attempted":
            try:fence.abort("deadline")
            except Exception:pass
        # Known IDs include all previously authenticated discoveries and the
        # controller terminal's acknowledged ID; cleanup verifies ownership.
        if fence.now()<cleanup_deadline:
            clean=identity.cleanup(provider,known_ids=known,pause=fence.pause)
    except Exception as exc:
        log(event="cleanup_failure",kind=type(exc).__name__)
    covered=bool(terminal and terminal.get("create_state") in ("not_submitted","acknowledged") and
                 (terminal.get("create_state")!="acknowledged" or bool(known)))
    review=dict(activation=fence.activation,plan_ref=fence.plan,cleanup=bool(clean and covered and fault is None),
                known=sorted(known),observed_live=observed,closed=covered,fault=fault)
    fence.box.publish_message("terminal-review",review)
    return review
