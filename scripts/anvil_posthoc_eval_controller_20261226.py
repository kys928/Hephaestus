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

def verify_split_guards(packet):
    s=packet.get('staging',{}).get('guard',{});i=packet.get('inference_guard',{});early=packet.get('early_cuda_admission',{})
    if not (s.get('source_read_only_domain') is True and s.get('metadata_blocked') is True and s.get('gpu_ioctls_allowed') is False and i.get('global_open_read_write_denied') is True and i.get('metadata_blocked') is True and i.get('gpu_device_count',0)>=2 and packet.get('training_executed') is False and packet.get('promotion_authorized') is False and early.get('scalar_probe') is True and early.get('model_loaded') is False and early.get('guard',{}).get('global_open_read_write_denied') is True and early.get('device')==packet.get('inference_device') and early.get('guard',{}).get('physical_gpu_nodes')==i.get('physical_gpu_nodes')):
        raise PermissionError('split guard evidence differs')
    for guard in (i,early.get("guard",{})):
        if guard.get("proc_task_write_scope")!="self_numeric_task_only" or guard.get("proc_task_write_mask")!=(1<<1|1<<14) or guard.get("proc_thread_comm_verified") is not True:
            raise PermissionError("narrow self-task CUDA proof differs")
    fixture_ref=digest({"schema":"anvil.inference-handoff-fixture.v1","pre_staging":True,"model_loaded":False})
    expected={"schema":"anvil.inference-handoff.v1","preflight_ref":digest(early),"stage_fixture_ref":fixture_ref,
              "typed_paths_verified":True,"env_paths_verified":True,"staged_empty":True,"model_loaded":False}
    if packet.get("inference_handoff")!=expected:raise PermissionError("actual inference handoff receipt differs")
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
            for name in status["rows"]:
                if name in retained:continue
                packet=client.artifact(name)
                if packet["row_ref"]!=digest(packet["row"]) or name!=packet["row_ref"][7:]+".json":
                    raise PermissionError("row digest differs")
                replay_document(packet["row"]["trace"],initial_prefix=packet["row"]["initial"])
                if broker.retain_verified(name,packet) is not True:raise PermissionError("row custody failed")
                retained.append(name);rows.append(packet['row'])
            if status["state"]=="complete":
                if len(retained)!=2:raise PermissionError("incomplete first pair")
                packet=client.artifact("result.json")
                verify_split_guards(packet)
                if packet["report"]["complete"] or packet["report"]["completed_rows"]!=2 or packet["report"]["reports"]["trained"]["n"]!=1:
                    raise PermissionError("minimum paired receipt differs")
                registry=(Path(__file__).resolve().parents[1]/"configs/models/hephaestus_role_model_stack_v1.json").read_bytes()
                if summarize(freeze(registry),rows)!=packet["report"]:raise PermissionError("independent paired result differs")
                if broker.retain_verified("result.json",packet) is not True:raise PermissionError("result custody failed")
                terminal={"result_ref":digest(packet),"failure":None};break
            if status["state"]=="failed":
                allowed={"inference_handoff_start","inference_handoff_verified","inference_child_inputs_verified","gateway_ready","base_stage","trained_stage","adapter_stage","stage_receipt","stage_receipt_written","stage_child_exit","inference_child_start","inference_guard_start","inference_guard_installed","inference_preflight_guard_start","inference_preflight_guard_installed","inference_preflight_cuda","cuda_probe","frozen_actor_setup","paired_rollout","retention"} | {"adapter_"+r+"_"+p for r in ("judge","diagnosis","planner","controller","evaluator") for p in ("open","copy","verified")}
                failure=status.get("failure")
                import re
                worker_diagnostic={"stage":status.get("stage") if status.get("stage") in allowed else None,"failure":failure if isinstance(failure,str) and re.fullmatch(r"[A-Za-z0-9_-]{1,80}",failure) else None,
                    "adapter_failure":status.get("adapter_failure"),"cuda_diagnostic":status.get("cuda_diagnostic"),"worker_exception_detail":status.get("worker_exception_detail"),"stage_evidence":status.get("stage_evidence")}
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
    verified=bool(terminal and terminal.get("failure") is None and broker.verify_pair_receipt())
    review={"scope_ref":ref(scope),"independent_cleanup_confirmed":confirmed,"known_ids":sorted(known),"receipt_verified":verified}
    broker.publish_review(review)
    return review
