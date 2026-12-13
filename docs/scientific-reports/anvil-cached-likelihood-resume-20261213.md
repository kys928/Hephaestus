# Resume the actual cooperative population after Diagnosis likelihood rejection

## Observed real run

Pod c1s3ac9l11zias executed the bounded CPU AdamW runtime at source
5ecdb179b8dc6975efede713dfe76413df2799b6. The operator's log records all
five opportunity trajectories, 24 counterfactual branches, and a real
Judge optimizer update. Judge changed 3,277,383,034 parameters with eight
CPU workers, 7.963 seconds in AdamW, cold tensor verification and Global
copy/readback. Its committed checkpoint is:
sha256:de22aa4efb5492ad02a8e0c6edd2747d8dfe3a6062155127fe65c0bff67de308.
Diagnosis rejected its first record during differentiable masked likelihood
replay; no Diagnosis optimizer update was reported. The remaining three
roles did not begin optimization. There is no complete population export.

## Repair

The existing full-sequence BF16 path can numerically differ from the
original cached shape. The exact cause and magnitude of this particular
Diagnosis delta were not logged, so do not claim a measured root-cause
isolation. For manual non-Judge roles only, the runtime first attempts
the original fast differentiable likelihood. If its finite score misses
the unchanged tolerance, it invokes a bounded cached reverse-mode replay.
The actual retained tokens, action, original behavior logprob, policy,
grammar, counterfactual reward, advantage, preservation targets, loss
coefficients and optimizer are unmodified. It does not substitute a new
FP32 behavior policy or rewrite the denominator.

The repair records the forward cache history as a prompt state plus
new K/V slices, including sliding-window offsets. The gradient-enabled
forward pass drops each graph immediately. Reverse recomputation uses
one cached token-forward graph at a time, carrying all K/V adjoints
through each prior state, including prefill. The layer checkpoint helper
makes mutable cache updates functional so checkpoint recomputation cannot
append twice. Recomputed cache states must match the forward tape.
The original likelihood tolerance remains max(0.1, 0.002 * tokens).
No tolerance increase or surrogate gradient. The repaired backward
contributes to the same global gradient clipping and actual AdamW step.
This is slower than full-sequence replay where the latter is valid;
actual CUDA memory and timing remain unmeasured.

## Preservation / execution

The current scientific binding, round runtime reference, AdamW profile
and original per-role recovery key are retained. The new numerical repair
has a separate receipt profile reference and records the actual fallback
path. For the operator's saved recovery ID
b99b7440abf1491a9385245636890aa8097ba021, require the exact persisted Judge
receipt/checkpoint above and recover all five existing trajectories and
branches. If expected data or the persisted update binding is missing,
fail rather than regenerate or reoptimize. Restore the already-persisted
Judge checkpoint with the existing byte/hash checks and proceed to
Diagnosis, Planner, Controller and Evaluator. All new real updates are
retained incrementally. The owner operates the Pod directly; no new
paid diagnostic, deadline, budget ceiling, evaluation mutation or
production promotion is authorized by this change.

Intended command after the replacement image is built:

```sh
anvil-train --run --resume --retain
```

CPU regression includes actual random Ministral3, Qwen3 and Granite
architectures, dynamic/sliding caches, reference cached gradients,
BF16 CPU optimizer execution, and no-regeneration/no-reoptimization
tests. These tests are not claims of successful remaining real GPU
updates. Live Global readback of the existing Judge on the next Pod
and the four unfinished optimizer updates remain to be executed.
