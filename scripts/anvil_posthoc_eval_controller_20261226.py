"""Inference-specific controller and independent watchdog core.

Dependency injection intentionally separates qualification from live provider
binding. A production activation must pin exact source, image, transport,
journal and watchdog wiring; this module exposes no CLI activation.
"""
from datetime import datetime,timezone
from anvil_posthoc_eval_admission_20261226 import validate_admission,admit_teardown,ref
from hephaestus.schemas.anvil_ctde import digest
from hephaestus.training.anvil_ctde import replay_document
from pathlib import Path
from anvil_posthoc_eval_20261226 import freeze,summarize

def verify_capability(packet):
    if packet.get('mechanism')!='landlock_adapter_inventory_only' or packet.get('schema')!='anvil.capability-smoke.v1' or packet.get('purpose')!='read_only_mount_capability' or any(packet.get(k) is not False for k in ('model_loaded','inference_executed','training_executed','global_write_attempted')) or type(packet.get('read_only_global_supported')) is not bool or not isinstance(packet.get('steps'),list) or not packet['steps']:
        raise PermissionError('capability receipt scope differs')
    rows=packet["steps"][1:]
    if packet.get("roles_probed")!=len(rows) or packet.get("roles_verified")!=sum(x.get("verified") is True for x in rows) or len({x.get("role") for x in rows})!=len(rows) or any(x.get("role") not in ("judge","diagnosis","planner","controller","evaluator") for x in rows):
        raise PermissionError("adapter role receipt differs")
    for x in rows:
        role=x["role"];sha=x.get("expected_sha256","")
        import re
        if not re.fullmatch(r"[a-f0-9]{64}",sha) or x.get("path")!="hephaestus/runtime-models/role-mastery-v1/"+role+"/selected-adapter-"+sha[:24]+".tar.gz":
            raise PermissionError("adapter archive path differs")
        if x.get("verified") is True and (x.get("actual_sha256")!=sha or x.get("local_readback_sha256")!=sha or x.get("actual_bytes")!=x.get("expected_bytes")):
            raise PermissionError("adapter verification claim differs")
    return True

def utcnow():return datetime.now(timezone.utc)

def run_controller(scope,*,broker,provider,transport,clock=utcnow):
    """Single allocation and one authenticated start. Broker owns durable
    intent, independent grants, evidence and watchdog reconciliation.
    No allocation or start retry, including ambiguous provider response.
    """
    operation=scope["operation_id"];known=[];attempted=False;started=False
    terminal=None;retained=[];rows=[];worker_diagnostic=None
    try:
        # The independent watchdog must publish a grant for this exact scope,
        # not merely say that its process exists.
        watchdog=broker.watchdog_grant(scope)
        live=provider.readonly_admission(scope)
        admitted=validate_admission(scope,now=clock(),watchdog=watchdog,live=live)
        if broker.consume_once(scope,admitted) is not True:
            raise PermissionError("durable allocation admission missing")
        if broker.watchdog_still_active(scope) is not True:
            raise PermissionError("watchdog absent immediately before allocation")
        attempted=True
        pod=provider.create_once(scope,admitted)
        known=[pod]
        if provider.verify_owned(pod,scope) is not True:raise PermissionError("Pod ownership differs")
        if broker.watchdog_still_active(scope) is not True:raise PermissionError("watchdog absent")
        client=transport.connect(pod,scope)
        if client.status().get("pod_id")!=pod:raise PermissionError("gateway pod differs")
        started=True
        client.start_once() # lost response is not retryable
        while clock()<datetime.fromisoformat(admitted["work_deadline"]):
            if broker.watchdog_still_active(scope) is not True:raise PermissionError("watchdog absent")
            status=client.status()
            if status.get("pod_id")!=pod:raise PermissionError("gateway pod differs")
            if status["rows"]:raise PermissionError("capability probe emitted model rows")
            if status["state"]=="complete":
                packet=client.artifact("result.json")
                verify_capability(packet)
                if broker.retain_verified("result.json",packet) is not True:raise PermissionError("diagnostic custody failed")
                terminal={"result_ref":digest(packet),"failure":None,"diagnostic":packet};break
            if status["state"]=="failed":
                allowed={"gateway_ready","mount_verified","cuda_probe","base_stage","trained_stage","frozen_actor_setup","paired_rollout","retention"}
                failure=status.get("failure")
                import re
                worker_diagnostic={"stage":status.get("stage") if status.get("stage") in allowed else None,
                    "failure":failure if isinstance(failure,str) and re.fullmatch(r"[A-Za-z0-9_-]{1,80}",failure) else None}
                raise RuntimeError("worker failed")
            broker.wait_bounded()
        if terminal is None:raise TimeoutError("work deadline")
    except Exception as exc:
        terminal={"result_ref":None,"failure":type(exc).__name__}
    finally:
        # Never rely on this primary cleanup alone; independently monitored
        # watchdog must perform exact-operation discovery and readback.
        terminal.update(operation_id=operation,known_ids=known,create_attempted=attempted,
                        start_attempted=started,retained_rows=retained,worker_diagnostic=worker_diagnostic)
        try:broker.publish_terminal(terminal)
        finally:provider.cleanup_exact(operation,known)
    return terminal

def run_watchdog(scope,*,broker,provider,clock=utcnow):
    """Independent process must acquire its own provider and durable broker.
    Keep discovering exact owned resources until hard deadline if create
    acceptance was ambiguous; never delete unrelated resources.
    """
    operation=scope["operation_id"];hard=datetime.fromisoformat(scope["hard_deadline"])
    work=datetime.fromisoformat(scope["work_deadline"])
    known=set()
    broker.publish_independent_grant(scope)
    try:
        while clock()<hard:
            try:
                terminal=broker.read_terminal(scope)
                if terminal:
                    known.update(terminal["known_ids"])
                known.update(provider.discover_exact(operation))
                if terminal or clock()>=work or broker.abort_requested(scope):
                    provider.cleanup_exact(operation,sorted(known))
                    if terminal and (not terminal["create_attempted"] or terminal["known_ids"]) and not provider.discover_exact(operation):
                        break
                elif known:
                    for pod in sorted(known):
                        if provider.verify_owned(pod,scope) is not True:raise PermissionError("watchdog Pod scope differs")
            except Exception:
                # A lost independent observation cannot imply safety. Announce
                # abort, attempt cleanup, and keep observing until deadline.
                try:broker.publish_abort(scope)
                except Exception:pass
                try:provider.cleanup_exact(operation,sorted(known))
                except Exception:pass
            broker.wait_bounded()
    finally:
        provider.cleanup_exact(operation,sorted(known))
    discovery=provider.discover_exact(operation);known.update(discovery)
    proof=provider.independent_readback(operation,sorted(known))
    confirmed=admit_teardown(sorted(known),proof,discovery_empty=not discovery,operation_id=operation)
    terminal=broker.read_terminal(scope)
    verified=bool(terminal and terminal.get("failure") is None and broker.verify_capability_receipt())
    review={"scope_ref":ref(scope),"independent_cleanup_confirmed":confirmed,"known_ids":sorted(known),"receipt_verified":verified}
    broker.publish_review(review)
    return review
