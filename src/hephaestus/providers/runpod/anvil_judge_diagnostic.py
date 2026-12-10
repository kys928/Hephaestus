"""Inactive controller-side Judge v2 receipt admission.

No allocation, workflow activation, training, or provider credentials here.
The caller must supply the already authenticated and identity-fenced gateway,
an admitted one-shot plan and its separate retained mailbox.
"""
import math
import re
from decimal import Decimal
from hephaestus.llm.anvil_likelihood_diagnostics import PHASES,SAMPLE_KEYS,validate_receipt_list
from hephaestus.schemas.anvil_ctde import digest
from hephaestus.providers.runpod.anvil_live_transport import WorkerOperationFailure
from hephaestus.providers.runpod.execution import RunPodApiError

SCHEMA="anvil.judge-likelihood-envelope.v2"
OOM_ACTIVATION="42385e3e35f807b847d75b9f7993fbfaa7b23c56"
OOM_PLAN="sha256:e18b9f3f5717be394d81dbaa851f7937cccf6098c5fed1d95a1c6f9f38b75a84"
OOM_POD="qrppusz3r2jqvy"
JUDGE_ADAPTER_SHA256="086d6b779fc27bd70f9e5a3c4cbfc056490a203da192d719bf23d65ff5660abd"
IDENTITY={"schema":"anvil.judge-likelihood-probe.v2",
          "gpu_name":"NVIDIA RTX PRO 6000 Blackwell Server Edition","compute_capability":[12,0],
          "torch":"2.8.0+cu128","cuda":"12.8","global_mount_verified":True,
          "role":"judge","model_id":"microsoft/Phi-4-mini-instruct",
          "revision":"cfbefacb99257ffa30c83adab238a50856ac3083",
          "registry_ref":"sha256:b48e3bb7cdc7f397cbdfb99384786c0d4b9c81e5ef0d404df6575f5a34a01b7d",
          "manifest_ref":"sha256:8733d63099a9922863416cf50ad612cc3c3fcafd63404dc8c931f4cf92a63885",
          "staged_bytes":7693941682,"staged_files":11,"source_hashes_verified":True,
          "local_index_verified":True,"optimizer_steps":0,"persistent_model_writes":False,
          "alternate":"native_selected_logits_measured"}
RESULT_KEYS=set(IDENTITY)|SAMPLE_KEYS|{"pod_id","vram_bytes","adapter_sha256","parameter_count",
    "peak_cuda_bytes","measurements","activation_checkpoint_layers","teacher_cache_bytes","production_replay_qualified"}
MEASUREMENT_KEYS={"logprob","absolute_delta","within_tolerance","grad_enabled","requires_grad","backward_executed","finite_nonzero_grad"}

def _match(value,expected):
    return type(value) is type(expected) and value==expected

def verify_envelope(envelope,pod_id):
    """Return sanitized bounded evidence and a separately computed verdict."""
    if not isinstance(pod_id,str) or not re.fullmatch(r"[A-Za-z0-9]{4,40}",pod_id):
        raise ValueError("invalid expected Pod")
    keys={"schema","status","sample","phase_receipts","result"}
    if not isinstance(envelope,dict) or envelope.get("schema")!=SCHEMA:
        raise ValueError("invalid envelope schema")
    status=envelope.get("status")
    if status not in ("completed","timeout","worker_failed") or set(envelope)!=(keys|({"failure"} if status=="worker_failed" else set())):
        raise ValueError("invalid envelope status or shape")
    sample=envelope["sample"];rows=validate_receipt_list(envelope["phase_receipts"],sample)
    result=envelope["result"]
    admitted={"schema":SCHEMA,"status":status,"sample":sample,"phase_receipts":rows,
              "result":None,"production_replay_qualified":False,"native_replay_qualified":False}
    if status!="completed":
        if result is not None:raise ValueError("partial result cannot claim qualification")
        if status=="worker_failed":
            if not isinstance(envelope["failure"],dict):raise ValueError("invalid worker failure")
            admitted["failure"]=WorkerOperationFailure("qualify",{"detail":envelope["failure"]}).diagnostic
        return admitted
    if sample is None or len(rows)!=2*len(PHASES) or not isinstance(result,dict) or set(result)!=RESULT_KEYS:
        raise ValueError("incomplete completed result")
    if result["pod_id"]!=pod_id or any(not _match(result[k],v) for k,v in IDENTITY.items()):
        raise PermissionError("result identity differs")
    if any(not _match(result[k],sample[k]) for k in SAMPLE_KEYS):
        raise PermissionError("result sample differs")
    for k in ("vram_bytes","parameter_count","peak_cuda_bytes","activation_checkpoint_layers","teacher_cache_bytes"):
        if type(result[k]) is not int or result[k]<=0:raise ValueError("missing numeric evidence")
    if result["vram_bytes"]<90*1024**3 or rows[0]["memory"]["total_bytes"]<90*1024**3:
        raise ValueError("GPU capacity differs")
    if result["peak_cuda_bytes"]!=max(r["memory"]["peak_allocated_bytes"] for r in rows):
        raise ValueError("phase peak summary differs")
    if result["adapter_sha256"]!=JUDGE_ADAPTER_SHA256:
        raise ValueError("adapter reference differs")
    completed={r["phase"]:r for r in rows if r["status"]=="completed" and r["phase"]!="teacher_cache"}
    measurements=result["measurements"]
    if not isinstance(measurements,dict) or set(measurements)!=set(completed):
        raise ValueError("measurement matrix differs")
    verdicts={}
    for name,row in completed.items():
        m=measurements[name];delta=abs(row["total"]-sample["old_logprob"])
        within=delta<=sample["tolerance"];grad=name.endswith("checkpointed")
        if not isinstance(m,dict) or set(m)!=MEASUREMENT_KEYS:
            raise ValueError("measurement shape differs")
        if (not _match(m["logprob"],row["total"]) or type(m["absolute_delta"]) not in (int,float)
                or not math.isclose(m["absolute_delta"],delta,rel_tol=1e-12,abs_tol=1e-12)
                or m["within_tolerance"] is not within or m["grad_enabled"] is not grad
                or m["requires_grad"] is not grad or m["backward_executed"] is not row["backward_executed"]
                or m["finite_nonzero_grad"] is not row["finite_nonzero_grad"]
                or row["backward_executed"] is not (grad and within)):
            raise ValueError("measurement evidence differs")
        verdicts[name]=within and row["backward_executed"] and row["finite_nonzero_grad"]
    production=verdicts["production_full_grad_checkpointed"]
    if result["production_replay_qualified"] is not production:raise ValueError("production verdict differs")
    admitted.update(result=result,production_replay_qualified=production,
                    native_replay_qualified=verdicts["native_full_grad_checkpointed"])
    return admitted

def execute_and_retain(client,box,*,activation,plan_ref,pod_id):
    """Identity-fenced transport supplied by caller; immutable readback before verdict."""
    if not isinstance(activation,str) or not re.fullmatch(r"[a-f0-9]{40}",activation):
        raise ValueError("invalid activation")
    if not isinstance(plan_ref,str) or not re.fullmatch(r"sha256:[0-9a-f]{64}",plan_ref):
        raise ValueError("invalid plan")
    intent=box.allocation_intent(plan_ref)
    if (not isinstance(intent,dict) or intent.get("activation")!=activation or intent.get("plan_ref")!=plan_ref
            or digest(intent.get("placement"))!=plan_ref):
        raise PermissionError("missing or differing consumed intent")
    evidence=verify_envelope(client.execute("qualify",b"{}"),pod_id)
    receipt={"schema":"anvil.judge-controller-receipt.v2","activation":activation,
             "plan_ref":plan_ref,"pod_id":pod_id,"evidence":evidence}
    box.publish_message("telemetry-000000",receipt)
    if box.read_message("telemetry-000000")!=receipt:raise PermissionError("receipt readback differs")
    return receipt

def verify_previous_oom(provider,box,frozen):
    """Read-only custody gate; no allocation or cleanup side effects."""
    if frozen.get("schema")!="anvil.judge-replay-oom-summary.v1" or frozen.get("run_id")!=48596355496:
        raise PermissionError("previous run identity differs")
    t=frozen["controller"];w=frozen["watchdog"];intent=box.allocation_intent(OOM_PLAN)
    if not (intent and intent.get("activation")==t["activation"]==w["activation"]==OOM_ACTIVATION
            and intent.get("plan_ref")==t["plan_ref"]==w["plan_ref"]==OOM_PLAN
            and digest(intent["placement"])==OOM_PLAN and t["scope"]==intent["placement"]
            and intent["region"] in t["scope"]["regions"] and 0<Decimal(intent["rate"])<=Decimal(t["scope"]["maximum_rate_usd"])
            and t["known"]==w["known"]==[OOM_POD] and t["cleanup"] is True and w["cleanup"] is True
            and t["baked_setup_verified"] is True and t["result"] is None
            and t["failure"]["worker"]["worker_exception"]=="OutOfMemoryError"
            and box.read_message("terminal-request")==t and box.read_message("terminal-review")==w):
        raise PermissionError("previous OOM custody differs")
    try:provider.get_pod(OOM_POD)
    except RunPodApiError as e:
        if e.status_code!=404:raise
    else:raise PermissionError("previous OOM Pod remains")

def run_qualified_diagnostic(client,box,*,activation,plan_ref,pod_id,expected_setup,startup_deadline,deadline,read_provider):
    """Run only the post-allocation portion, after caller's approved launch fence.

    This routine has no allocation or teardown capability. Its caller owns
    mandatory cleanup and an independent watchdog, even on any exception.
    """
    required={"source_sha256","lock_sha256","setup_payload_sha256"}
    if (not isinstance(expected_setup,dict) or set(expected_setup)!=required
            or any(not isinstance(v,str) or not re.fullmatch(r"[a-f0-9]{64}",v) for v in expected_setup.values())):
        raise PermissionError("missing exact baked setup pins")
    if startup_deadline.tzinfo is None or deadline.tzinfo is None or startup_deadline>deadline:
        raise ValueError("invalid bounded deadlines")
    # Verify the exact consumed intent before touching the gateway.
    intent=box.allocation_intent(plan_ref)
    if (not isinstance(intent,dict) or intent.get("activation")!=activation or intent.get("plan_ref")!=plan_ref
            or digest(intent.get("placement"))!=plan_ref):
        raise PermissionError("missing or differing consumed intent")
    read_provider()
    setup=client.execute_setup(b"{}",deadline=startup_deadline)
    if setup!=expected_setup:raise PermissionError("baked setup differs")
    read_provider()
    client.deadline=deadline
    return execute_and_retain(client,box,activation=activation,plan_ref=plan_ref,pod_id=pod_id)

def qualify_then_cleanup(*,run,cleanup):
    """Compose the post-allocation stage with caller-owned mandatory teardown.

    Even a rejected receipt or failed custody write triggers cleanup. A cleanup
    failure is fatal, never a successful qualification. No retry or allocation.
    """
    try:
        return run()
    finally:
        if cleanup() is not True:
            raise RuntimeError("mandatory diagnostic cleanup not confirmed")
