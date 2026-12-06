# Sequential five-specialist CTDE qualification — 2026-12-04

Research-only implementation. No production promotion, no cooperative LoRA, no change to the original five-role roster or frozen acceptance thresholds.

## Evidence

- Runtime and population-frontier implementation: 15636f8ec0f4324d22f863d5f44343679a49826b.
- Original-specialist composition and actual CPU equivalence/recovery tests: 077712271597f26900574293a39fc44ca57286f6.
- CPU optimizer staging, cached frozen-teacher logits, cold tensor verification: be6feba9955984eeae99ea76e18c8129eeb541e2.
- [Initial CPU qualification](https://github.com/kys928/Hephaestus/actions/runs/47372243916): 20 passed, 1 skipped.
- [Optimized CPU qualification](https://github.com/kys928/Hephaestus/actions/runs/47373060159), equivalence job 145180799141: 20 passed, 1 skipped. Original train-only history test skipped on shallow checkout. Small scripted-policy fixture, real differentiable parameter updates; not original-model or CUDA evidence. The overall run failed in the separate read-only funding preflight because a historical one-hour lease validator was incorrectly reused for longer estimates.
- Same run's pinned-model-metadata job 145180798798: exact five role revisions, sizes and file hashes; 57,704,195,176 payload bytes. Metadata is not mounted-file or model-load qualification. Existing priority pair 25,602,848,544 bytes; remaining three 32,101,346,632 bytes require verified staging/readback.
- 85f631d1c96582d26c11b68a64bd348742bf41f5 pins this manifest and fixes funding arithmetic without expanding prior paid authority. Full-history CPU checkout requested.
- 8717c37018fe0ea9b0590c0df92a5b19ddeb4148 adds the offline real single-GPU worker and scratch admission.
- [Read-only preflight](https://github.com/kys928/Hephaestus/actions/runs/47374163629), 16:17 UTC: exact Server Edition SKU had no reported stock.
- [Read-only preflight](https://github.com/kys928/Hephaestus/actions/runs/47374386236), job 145185494045, 16:18 UTC: LOW stock US-NC-2, US-NC-3, US-PA-1, USD 2.69/GPU-hour, 96 GB, global volume verified, no allocation. Illustrative 500 GB scratch allowance USD 0.08/hour; estimated USD 2.77/hour total. One and two hours fundable; four hours not fundable under read-only credit/reserve estimates. Quote and stock must be rechecked immediately before any separately approved paid launch.

## Execution

Use scripts/anvil_ctde_sequential_worker.py only inside a bounded, already-authorized Pod. It has no provider credentials or allocation path. The launch controller must bind the Pod, model manifest, train scenario identities, replay refs, frozen protocol, explicit CTDEPlan, and deadline. It must preserve checkpoints and receipts before deleting that Pod. The current two-GPU controller must not be used as if it were the new one-GPU launch controller.

For a new round, conservative scratch estimate is 6x pinned BF16 base payload per retained population, plus 20% and 20 GB; one round requires 435,470,205,268 free bytes by that estimate. Recommended initial 500 GB scratch. More rounds and retained orphan checkpoints grow disk needs. This is a conservative planning estimate, not a measured CUDA peak. CPU moment residency is largest active specialist only, with one parameter staged at a time; host RAM, actual model-loading speed, BF16 likelihood tolerance, and CUDA peak are not yet qualified. Recovery is host-local from the last committed whole round; do not claim cross-Pod recovery until separately verified. No paid launch or model payload transfer was made during this implementation session.

## Unfinished gates

1. Obtain fresh exact budget/region/SKU/time/disk authorization, verified capacity, and retainable private state storage; the historical consumed paid plan cannot be reused.
2. Stage and verify all five base model snapshots, exact train-only replay, and the pinned image against the sequential entry point. Test real CUDA cold restart and full-language-parameter changes for every role. No original-role CTDE optimizer step exists yet. Stop if real trajectory exposure does not cover every role; do not fabricate credit.
3. Before scientific training, freeze internal evaluation material separately from trainer, and bind the actual train plans and three seeds (271828, 314159, 161803). Current protected evaluation external-custody entry and acceptance file remain unchanged. Internal research can use a separate explicitly internal protocol with identical scientific thresholds; external confirmation cannot be asserted without the independent authority. No secret holdout was generated or exposed in this session.
4. Execute the full campaign only after a real round and evidence retention pass. No claim of scientific improvement until actual matched protected evaluation and role-retention data exist. For causal cooperation claims include a matched preservation-only control. No scientific metric is available today.

The temporary read-only CPU/preflight workflow is retired after dispatch; the inactive template is retained for review. The earlier permanent workflow failures during activation included the temporary workflow allowlist mismatch. No permanent workflow policy was weakened.
