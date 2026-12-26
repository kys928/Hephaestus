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

import re
CUDA_STEPS={"guard_install","arm_exit","arm_deadline","torch_import","torch_version","compiled_cuda","cuda_device_count","cuda_is_available","cuda_bf16","cuda_device_properties","gpu_name","gpu_memory","gpu_compute_capability","cuda_scalar_allocate","cuda_scalar_sync","cuda_scalar_readback","cuda_scalar_cleanup"}
CUDA_OBSERVATIONS={"torch_version","compiled_cuda","logical_devices","cuda_available","bf16_supported","name","total_memory","compute_capability"}
CUDA_HINTS={"permission denied","operation not permitted","no cuda gpus","cuda driver","driver version","cuda initialization","not supported","libcuda","nvidia-uvm","device count"}
def validate_cuda_diagnostic(diag):
    if not isinstance(diag,dict) or set(diag)!={"step","exception","errno","path","observed","hints"} or diag["step"] not in CUDA_STEPS or not isinstance(diag["exception"],str) or not re.fullmatch(r"[A-Za-z_]{1,60}",diag["exception"]):
        raise PermissionError("invalid CUDA diagnostic")
    if diag["errno"] is not None and type(diag["errno"]) is not int:raise PermissionError("invalid CUDA errno")
    if diag["path"] is not None and (not isinstance(diag["path"],str) or not re.fullmatch(r"/dev/(?:nvidia[0-9]+|nvidiactl|nvidia-uvm|nvidia-uvm-tools|nvidia-modeset|nvidia-caps/nvidia-cap[0-9]+)",diag["path"])):raise PermissionError("invalid CUDA path")
    o=diag["observed"]
    if not isinstance(o,dict) or set(o)-CUDA_OBSERVATIONS:raise PermissionError("invalid CUDA observations")
    for v in o.values():
        if v is None or type(v) in (int,bool):continue
        if isinstance(v,str) and len(v)<=128 and (v=="<unreported>" or re.fullmatch(r"[A-Za-z0-9 .()+_-]+",v)):continue
        if isinstance(v,list) and len(v)==2 and all(type(x) is int for x in v):continue
        raise PermissionError("invalid CUDA observation value")
    if not isinstance(diag["hints"],list) or any(x not in CUDA_HINTS for x in diag["hints"]):raise PermissionError("invalid CUDA hints")
    return diag

ARMS=("native","common","landlock_only","seccomp_only","full")
def verify_trace(x):
    if set(x)!={"records","truncated"} or type(x["truncated"]) is not bool or not isinstance(x["records"],list) or len(x["records"])>100:raise PermissionError("trace scope differs")
    for e in x["records"]:
        if set(e)!={"syscall","path","errno","count"} or not re.fullmatch(r"[a-zA-Z0-9_]{1,60}",e["syscall"]) or e["errno"] not in ("EACCES","EPERM","EROFS","ENODEV","ENXIO") or type(e["count"]) is not int or e["count"]<=0:raise PermissionError("trace entry differs")
        if e["path"] is not None and (len(e["path"])>240 or not re.fullmatch(r"/(?:dev(?:/[A-Za-z0-9_./:+-]+)?|proc/(?:driver/nvidia|self|devices)(?:/[A-Za-z0-9_./:+-]+)?|sys(?:/[A-Za-z0-9_./:+-]+)?|usr/(?:lib|local/cuda)(?:[A-Za-z0-9_./:+-]*)|etc(?:/[A-Za-z0-9_./:+-]+)?|tmp(?:/[A-Za-z0-9_./:+-]+)?|var/tmp(?:/[A-Za-z0-9_./:+-]+)?)",e["path"])):raise PermissionError("trace path differs")
def verify_capability(packet):
    if set(packet)!={"schema","purpose","global_mounted","model_loaded","inference_executed","training_executed","global_write_attempted","trace_status","trace","arms"} or packet["schema"]!="anvil.cuda-guard-factorial.v1" or packet["purpose"]!="same_sku_guard_layer_isolation" or any(packet[k] is not False for k in ("global_mounted","model_loaded","inference_executed","training_executed","global_write_attempted")):
        raise PermissionError("factorial scope differs")
    if packet["trace_status"] not in ("not_installed","unavailable","trace_exited","trace_failed","insufficient_time"):raise PermissionError("trace state differs")
    verify_trace(packet["trace"])
    rows=packet["arms"]
    if not isinstance(rows,list) or len(rows)!=5 or [r.get("arm") for r in rows]!=list(ARMS):raise PermissionError("factorial roster differs")
    for x in rows:
        if set(x)!={"arm","status","guard","device","scalar_probe","diagnostic","driver","device_nodes","trace"} or x["status"] not in ("passed","failed") or x["scalar_probe"] is not (x["status"]=="passed"):raise PermissionError("scalar receipt differs")
        g=x["guard"];m=x["arm"]
        if m=="native" and g is not None:raise PermissionError("native guard differs")
        if g is not None and m=="common" and g!={"common_only":True}:raise PermissionError("common guard differs")
        if g is not None and m=="seccomp_only" and g!={"metadata_blocked":True,"landlock_applied":False}:raise PermissionError("seccomp guard differs")
        if g is not None and m in ("landlock_only","full"):
            if g.get("global_open_read_write_denied") is not True or g.get("metadata_blocked") is not (m=="full") or g.get("gpu_device_count",0)<2 or len(g.get("physical_gpu_nodes",[]))!=1:raise PermissionError("Landlock/full receipt differs")
        d=x["driver"]
        if d is not None:
            if set(d)!={"call","code","name","errno","exception"} or d["call"]!="cuInit" or any(d[k] is not None and type(d[k]) is not int for k in ("code","errno")) or d["name"] is not None and not re.fullmatch(r"CUDA_[A-Z0-9_]{1,100}",d["name"]) or d["exception"] is not None and not re.fullmatch(r"[A-Za-z_]{1,60}",d["exception"]):raise PermissionError("direct driver receipt differs")
        seen=set()
        for n in x["device_nodes"]:
            if set(n)!={"path","major","minor","mode","open_errno","open_rw"} or n["path"] in seen or not re.fullmatch(r"/dev/(?:nvidia[0-9]+|nvidiactl|nvidia-uvm|nvidia-uvm-tools|nvidia-modeset|nvidia-caps/nvidia-cap[0-9]+)",n["path"]) or any(type(n[k]) is not int or n[k]<0 for k in ("major","minor","mode")) or type(n["open_rw"]) is not bool or n["open_errno"] is not None and type(n["open_errno"]) is not int:raise PermissionError("device path receipt differs")
            seen.add(n["path"])
        verify_trace(x["trace"])
        if x["status"]=="passed":
            d=x["device"]
            if x["diagnostic"] is not None or not isinstance(d,dict) or d.get("name")!="NVIDIA RTX PRO 6000 Blackwell Server Edition" or d.get("logical_devices")!=1 or d.get("total_memory",0)<90*1024**3 or d.get("compute_capability")!=[12,0] or m!="native" and g is None:raise PermissionError("scalar pass claim differs")
        else:validate_cuda_diagnostic(x["diagnostic"])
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
                allowed={"gateway_ready","scalar_native","scalar_common","scalar_landlock_only","scalar_seccomp_only","scalar_full"}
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
