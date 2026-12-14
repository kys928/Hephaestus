# Sealed checkpoint recovery, 2026-12-14

The real resumed run on Pod uy1vanfa2xicf9 recovered all five trajectories and
24 counterfactual branches and did not retrain Judge. Diagnosis completed
and was persisted at sha256:6ea615f84e0c18e2fd994af435b6fee49e6843326a0830971c985293666ee22e.
Planner completed its actual AdamW step (7,897,835,098 changed parameter
values; 26.757 seconds, eight workers) and sealed the full model and optimizer.
Its cold verification was interrupted by the optimizer-specific host-memory
admission guard during read-only optimizer-shard verification, not by an
observed CUDA or host OOM. The owner subsequently transferred and verified
103,590,788,269 bytes of Planner checkpoint payload to Global, reporting
PLANNER_BACKUP_VERIFIED=sha256:bad20aa6fa09ff57653cb9ee75f8d8fc247915b12ca72cbdf528c08cdfb33178.

## Recovery semantics

The original in-memory pre-save model fingerprint is no longer available.
Do not fabricate that comparison. For this one pinned incident checkpoint,
verify its exact manifest identity and complete bytes, lineage, replay
and optimizer profiles, actual update receipt and repaired sample
commitments; strictly cold-load and compare every serialized safetensors
tensor with the loaded model, requiring the exact tensor roster except
identical storage aliases. Independently verify all optimizer shards
against their sealed index. Record cold_reload_verified=true only after
these checks actually pass; mark pre_save_tensor_fingerprints_verified=false
and verification_mode=sealed_safetensors_and_optimizer_index. This is a
distinct exploratory recovery proof, not an assertion of the missing
pre-save comparison or a protected scientific acceptance result.

For future bounded manual updates, retain the sealed checkpoint and
content-addressed expected pre-save fingerprints before cold verification.
The key binds the actual update batch and original runtime. On
interruption, recover and compare to those fingerprints, not recompute the
optimizer step. An incomplete Global transfer still fails closed and
may require the original local files; no claim of automatic partial
transfer repair.

Read-only optimizer verification now has its own budget: 1 GiB per
reader, 1 GiB reserve, at most four workers; release the reloaded model
first and advise eviction of clean checkpoint pages if needed. The
original AdamW worker admission requirement is unchanged. No promise of
actual host RSS or CUDA peak is implied. The original FP32/BF16 training,
acceptance protocol, optimizer, trajectory archive, and recovery keys are
unchanged. Require exact persisted Judge and Diagnosis, and salvage the
exact pinned Planner before Controller and Evaluator.

No paid diagnostic, new Pod allocation or promotion is performed by CI.
Full live salvage, the remaining two model updates and complete export
must be demonstrated by the owner-operated run.
