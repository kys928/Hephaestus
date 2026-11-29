"""Load both original Anvil roles offline on an already-approved selected GPU Pod."""
import json
import hashlib
import sys
import os
from hephaestus.providers.runpod.anvil_hardware import check_cuda
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from anvil_live_pod_gateway import report_worker_error
from anvil_stage_priority_models import MANIFEST_REF, run as verify_snapshot_files
from hephaestus.production.original_cuda_identity import build_original_role_reasoner, verified_original_roles
from hephaestus.providers.runpod.global_volume import GlobalVolumeConfig, global_role_archive_source
from hephaestus.storage.filesystem import FileSystemArtifactStore

GLOBAL = "cmw51pjsk000007l9a0mv1jga"
REGISTRY_REF = "sha256:b48e3bb7cdc7f397cbdfb99384786c0d4b9c81e5ef0d404df6575f5a34a01b7d"


def main():
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    import torch
    from hephaestus.storage.verified import canonical_bytes
    from anvil_effective_environment import environment as inspect_environment
    print("ANVIL_WORKER_STAGE=environment_imports", flush=True)
    qualified = inspect_environment(Path(__file__).resolve().parents[1] / "requirements-anvil-live.lock")
    environment = {k: qualified[k] for k in ("python", "torch", "cuda")}
    environment["packages_sha256"] = hashlib.sha256(canonical_bytes(qualified["packages"])).hexdigest()

    pod_id = os.environ.get("RUNPOD_POD_ID", "")
    if not re.fullmatch(r"[A-Za-z0-9]{4,40}", pod_id):
        raise PermissionError("expected exact RunPod runtime identity")
    print("ANVIL_WORKER_STAGE=cuda_probe", flush=True)
    hardware = check_cuda(torch, os.environ["ANVIL_GPU_SKU"])
    sample = torch.ones((16, 16), device="cuda:0", dtype=torch.bfloat16)
    product = sample @ sample
    torch.cuda.synchronize(0)
    if product.device.type != "cuda" or product.dtype != torch.bfloat16 or not (product == 16).all().item():
        raise RuntimeError("BF16 CUDA smoke result differs")
    del sample, product
    print("ANVIL_WORKER_STAGE=global_mount", flush=True)
    volume = GlobalVolumeConfig(GLOBAL)
    if not os.path.ismount(volume.mount_path):
        raise PermissionError("approved Global Volume mount absent")
    cache = volume.mount_path / ("anvil-priority-models-v1-" + MANIFEST_REF[:16])
    if cache.resolve(strict=True) != cache:
        raise PermissionError("model cache traverses a link")
    # Recheck exact canonical base bytes on the actual mounted worker.
    print("ANVIL_WORKER_STAGE=model_manifest", flush=True)
    verify_snapshot_files(cache, planner_blobs=None)
    stack, _ = verified_original_roles(REGISTRY_REF)
    archives = global_role_archive_source(volume, stack)
    with TemporaryDirectory(prefix="anvil-offline-preflight-") as root:
        temp = Path(root)
        runtime = build_original_role_reasoner(
            expected_registry_digest=REGISTRY_REF, archive_source=archives, bucket=GLOBAL,
            model_cache=cache, adapter_cache=temp / "adapters",
            artifact_store=FileSystemArtifactStore(temp / "artifacts"),
        )
        try:
            for role in ("diagnosis", "planner"):
                spec = runtime.stack.resolve(role)
                torch.cuda.reset_peak_memory_stats(0)
                print(f"ANVIL_WORKER_STAGE={role}_adapter", flush=True)
                adapter = runtime.adapters.materialize(spec)
                print(f"ANVIL_WORKER_STAGE={role}_load", flush=True)
                runtime.generator._load(spec, runtime.contract.profile(role), adapter)
                receipt = {
                    "schema": "anvil.cuda-offline-load.v1", "pod_id": pod_id, "role": role,
                    "model_id": spec.model_id, "revision": spec.revision,
                    "adapter_sha256": spec.adapter.sha256,
                    "manifest_sha256": MANIFEST_REF, "cuda": torch.version.cuda,
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(0),
                    "generation_count": 0, "environment": environment, "bf16_cuda_probe": True, **hardware,
                }
                print(json.dumps(receipt, sort_keys=True), flush=True)
                runtime.generator.close()
        finally:
            runtime.generator.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        report_worker_error(error)
        raise SystemExit(1) from None
