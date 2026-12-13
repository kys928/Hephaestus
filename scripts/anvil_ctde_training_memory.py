"""Analytical admission floor, not a measured full-training peak."""
from hephaestus.schemas.anvil_ctde import ROLES
GIB=1024**3

def memory_plan(manifest,*,bounded_optimizer=False):
    if set(manifest)!=set(ROLES):raise PermissionError("five-role memory roster differs")
    rows={}
    for role,entry in manifest.items():
        # All original safetensors payloads are BF16; include headers and
        # any frozen weights conservatively. FP32 masters and gradients each 2x.
        weights=sum(x["bytes"] for name,x in entry["files"].items() if name.endswith(".safetensors"))
        if type(weights) is not int or weights<=0:raise ValueError("missing model payload")
        rows[role]={"bf16_payload_bytes":weights,"estimated_fp32_weights_bytes":2*weights,
            "estimated_gpu_weights_gradients_bytes":4*weights,"estimated_cpu_adam_moments_bytes":4*weights}
    biggest=max(x["bf16_payload_bytes"] for x in rows.values())
    host_floor=128*GIB
    extra={}
    if bounded_optimizer:
        from hephaestus.training.anvil_bounded_adamw import PROFILE,PROFILE_REF
        # Reserve for two FP32 payload-sized transient host copies plus
        # 8 GiB overhead, rounded up to an 8 GiB boundary. Moments are no
        # longer resident during model loading/saving/cold verification.
        unit=8*GIB
        host_floor=max(64*GIB,((4*biggest+unit+unit-1)//unit)*unit)
        extra={"optimizer_profile_ref":PROFILE_REF,"optimizer_offload":PROFILE,
               "maximum_optimizer_workspace_budget_bytes":PROFILE["maximum_workers"]*PROFILE["worker_workspace_budget_bytes"]}
    return {"schema":"anvil.training-memory-estimate.v1","roles":rows,
        "estimated_only":True,"minimum_host_bytes":host_floor,
        "minimum_free_gpu_bytes":4*biggest+8*GIB,
        "note":"Analytical admission floors; actual activations, host RSS, allocator and IO peaks remain unmeasured.",**extra}

def admit_memory(plan,host_bytes,free_gpu_bytes):
    if host_bytes<plan["minimum_host_bytes"]:raise RuntimeError("insufficient effective host RAM")
    if free_gpu_bytes<plan["minimum_free_gpu_bytes"]:raise RuntimeError("insufficient free VRAM for estimated weights and gradients")
    return {"effective_host_bytes":host_bytes,"free_gpu_bytes":free_gpu_bytes,"admission_floor_passed":True}
