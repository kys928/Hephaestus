# One-round sequential qualification launch — 2026-12-04

Operator approved the proposed one GPU, US-NC-2, RTX PRO 6000 Blackwell Server Edition 96 GB, 500 GB scratch, two-hour hard wall clock including teardown, USD 5.60 compute ceiling, one Pod maximum, mandatory termination. This is diagnostic qualification, not the three-seed scientific campaign.

Verified original clean branch 6978c621d7d856189f8418b550d410602a5ec523: six successful checks. Read-only preflight [47385144906](https://github.com/kys928/Hephaestus/actions/runs/47385144906) confirmed exact GPU stock LOW in approved region, USD 2.69/h GPU quote, USD 2.77/h estimate including scratch, funding sufficient for two hours, autopay false, existing Global Volume present. Stock is not confirmed allocation. Regional network volume fixed size 100 GB, insufficient for a full population. The follow-up S3 occupancy inventory [47385585091](https://github.com/kys928/Hephaestus/actions/runs/47385585091) was cancelled before a usable report. No credentials printed and no paid resources created.

## Prepared path

- Missing base snapshots (Controller, Evaluator, Judge), 32,101,346,632 pinned public bytes: download into host-local scratch; validate every length, SHA-256 and SafeTensors index; no automatic persistent model-cache expansion. Existing Global priority pair read-only.
- Keep live SQLite, model weights and AdamW states on host-local scratch; no SQLite/atomic-rename/flock on Global object storage.
- Export only a committed one-round five-role frontier to a new isolated Global prefix; hash-verify every file, retain consistent SQLite backup and content-addressed trajectories/credit/critic state; publish manifest last; cold restore helper to a fresh local root.
- [Controller](/scripts/anvil_ctde_sequential_control.py), exact [lease](/src/hephaestus/providers/runpod/anvil_ctde_sequential_lease.py), inactive controller and off-Pod watchdog templates. Fresh quote/stock, exact resource ownership, one-use retained allocation intent, no blind repeat POST, bounded deadline, terminal cleanup. No active paid workflow/configuration.
- [Pinned-image CPU readiness run](https://github.com/kys928/Hephaestus/actions/runs/47387091271) dispatched against 536bddc562f92ccb16fdaf4304902e6cffbb60fb; exact overlay artifact downloaded and SHA-256 verified. CPU image fixture and artifact publication must succeed before activation.
- Lightweight integration suites at 1cf1adacff9c83dc69ad13ffb0de8e0d3c8b4119 passed: 1327 tests per suite, 163 optional skips; full ML regression superseded/cancelled before terminal result. Full ML regression including one-round export/restore still required for final branch.

## Storage-cost gate

The approved USD 5.60 covers compute/scratch only. Approximately 346 GB full FP32 parameters + AdamW states (conservative base-payload multiple; actual checkpoint sizes unknown), before evidence and other files, cannot fit the existing 100 GB regional volume. Global is usage-billed and not a POSIX database disk. At the reported Global rate of USD 0.09/GB/month after the account's first 100 GB free, retaining 360 GB would add approximately USD 23.40–32.40 per month depending on remaining free allowance, plus requests. This is an estimate, not account-specific billing evidence. The exact existing Global usage was not returned by the REST metadata endpoint. Do not silently add an ongoing expense greater than the approved compute budget.

Paid activation requires an explicit persistent export byte and recurring-cost allowance, or a separately scoped disposable qualification that retains only compact evidence and does not promise full checkpoint persistence. The current controller intentionally rejects an unapproved storage export. No new Pod, no model payload download to paid storage, no actual specialist update, no scientific metric, no production promotion as of this record.

For initial diagnostic training, propose one complete CTDE round with seed 271828, one episode per anchor, one counterfactual alternative, one admitted role replay sample, original turn/token/experiment limits. No change to numerical acceptance thresholds. Missing exposure of any role fails the round; do not manufacture credit. This reduced-dose qualification does not replace the three-seed experiment. Require complete GPU evidence and durable readback before claiming success.
