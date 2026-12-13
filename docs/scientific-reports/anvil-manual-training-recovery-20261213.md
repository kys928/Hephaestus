# Manual cooperative training recovery — 2026-12-13

The prior real Blackwell campaign (activation b99b7440abf1491a9385245636890aa8097ba021)
completed model staging and collected cooperative data but exited at the retained
campaign authorization check. It performed zero specialist optimizer updates.
The operator copied the 27 MB evidence archive to Global and verified the source
and destination byte equality. Do not reinterpret it as a trained population.

## Operator-owned execution

The owner explicitly approved a manual-only launcher with no mandatory financial
or wall-clock envelope. The operator provisions, pays for, monitors and terminates
the Pod directly. Neither the launcher nor its worker allocates resources, holds
provider credentials, or terminates a Pod. Automated allocation/control paths
retain their original approval, budget, lease and watchdog requirements.
The optional manual --deadline/--rate-usd/--max-usd flags are operator-selected;
a budget estimate is not a real-time billing controller.

Intended command on the newly built image:
```sh
anvil-train --run --resume --retain
```

This defaults to the specific saved December 13 recovery ID; --recovery-id
selects a different explicit archive. Use --run --retain for a new one-round run.
Only one operator-owned Pod may write a recovery ID at a time. Use fresh private
scratch; old scratch is not deleted. The model/cache/replay integrity and memory
admission checks required to perform actual training remain in the run itself.
No separate paid diagnostic campaign is required or authorized.

Recovery reconstructs the original seeded curriculum and immutable policy roster.
Every matching authentic trajectory and counterfactual is checked by cold sandbox
replay, exact content references and original prefix/seed/policy identity.
Missing branches alone invoke models. Credit is recomputed from independent
outcomes; scripted prefix actions receive no credit. Existing original credit
records must match. Recovery of the real archive is not proven until it is read
on a Pod. The cache keeps up to two exact FP32 actors resident when memory admits;
all rollout actors are released before optimization. No precision change.
Each verified optimizer checkpoint is copied and read back to Global before
publishing its recovery receipt. Later retries reuse fully committed role
checkpoints; interrupted individual updates/transfers may need recomputation or
manual cleanup of an uncommitted conflicting object. No deletion of old evidence
or automatic promotion. The whole population remains atomic and only complete
after all five real role updates and final export. Protected evaluation and the
scientific acceptance protocol are unchanged. The retained one-round byte ceiling
remains 360 GB; storage is not free. Actual GPU training and improvement remain
unverified.
