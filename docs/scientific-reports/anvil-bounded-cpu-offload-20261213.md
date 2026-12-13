# Bounded CPU optimizer offload — December 13, 2026

## Incident and design scope

The owner selected the same RTX PRO 6000 Blackwell GPU model but RunPod
allocated a container memory.max of 93,999,996,928 bytes (87.54 GiB).
The previous runtime required 128 GiB. The hardware constraint is real:
the largest specialist has an estimated 71,344,492,768 bytes (66.44 GiB)
of FP32 AdamW moment payload, excluding other host memory.

The owner authorized redesign, not another paid diagnostic. The manual
one-round runtime now uses bounded, sharded CPU AdamW. The original automated
execution and legacy resident CPUAdamW retain their original admission rules.

## Implementation and invariant

- Full FP32 model parameters and globally clipped gradients remain on GPU
  during the optimizer phase. Preserve the existing loss, learning rate,
  AdamW hyperparameters, exact original role replay and numerical profile.
- Logical parameter tiles are at most 16 MiB; no full-parameter CPU staging
  requirement. Tiles can cover noncontiguous tensors. Aggregate each
  shard to at most 128 MiB of parameter values (256 MiB of moments).
- Up to eight independent worker threads use the native non-fused PyTorch
  AdamW functional kernel, one intra-op thread per worker. Concurrency is
  bounded by affinity, CPU quota and reclaimable memory; the workspace
  budget is 1 GiB per worker, with 8 GiB additional host reserve. This is
  an analytical resource budget, not a measured operating-system RSS cap.
- Each worker emits its actual FP32 moment shard and tensor fingerprint
  as it completes. Persist the state in private local scratch. No full
  resident moment collection or monolithic optimizer.pt write.
- Incorporate completed shards via hardlinks into the atomically sealed
  role checkpoint; then the existing eight-worker transfer/readback
  path persists model and optimizer files on Global. Cold verification
  streams optimizer shards; no full optimizer reload and no needless
  frozen teacher reload for model tensor verification. Standard HF model
  safetensors export uses 1 GB target shards (large indivisible tensors
  may exceed the target), not an alternative model format.
- Real role updates, per-role Global persistence and atomic whole-population
  publication remain mandatory. No protected evaluation or promotion.
- The manual admission floor is now derived from twice the largest FP32
  model payload plus 8 GiB margin, rounded to the next 8 GiB boundary
  (80 GiB for these models). The 96 GB GPU and existing 550 GB container
  disk recommendation are unchanged. The 360 GB persistent scope remains.
  Physical host RAM is not mistaken for container-available RAM.
- The saved original rollout and counterfactual archive is unchanged.
  The optimizer profile is committed separately in the new worker plan,
  runtime binding and receipts, not in the rollout's scientific binding.
  Existing trajectory recovery is preserved. The sharded optimizer format
  is used only by the manual runtime; legacy optimizer.pt consumers must
  use their original runtime. A partially completed optimizer step is not
  a published checkpoint; fully persisted specialist updates remain reusable.

## Verification scope

CPU tests compare the native resident optimizer with bounded parallel
updates across multiple steps, noncontiguous tensors and skipped gradients,
including actual cold state restore and corrupted-shard rejection. The
five-role tiny model fixture tests interrupted/resumed sharded training
and retained checkpoint export. The exact reported 94 GB cgroup limit is
used for the admission regression test. These are engineering tests;
full-scale CUDA memory, actual throughput and scientific improvement are
not established until the authorized real training run executes. Disk and
Global transfer still have unavoidable IO costs; no throughput guarantee.

The unchanged intended command is:

```sh
anvil-train --run --resume --retain
```

No mandatory budget or time limit is added to operator-owned Pods.
