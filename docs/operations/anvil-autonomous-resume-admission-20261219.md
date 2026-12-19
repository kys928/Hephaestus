# Anvil retained cooperative round — autonomous resume admission, 2026-12-19

Status: **blocked before allocation by authenticated insufficient funding**. No new GPU Pod, optimizer update, checkpoint write, or promotion was performed.

## Exact recovery scope

Owner approved one bounded autonomous continuation of recovery `b99b7440abf1491a9385245636890aa8097ba021`: RunPod EU-CZ-1, one NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB), maximum $2.80/hour, two hours, $6 additional compute spend, existing Global storage, automatic termination, no promotion. Preserve the existing one-round 360 GB persistent checkpoint ceiling and all frozen scientific inputs; no protected evaluation or extra round. This approval has not been consumed by an allocation. Recheck approval validity and live funding before any future allocation.

Qualified worker source: `0cac5f6c272a06f4f5a4872507c9bee287ff4cf6`; image `ghcr.io/kys928/hephaestus-anvil-runtime@sha256:101218d175fe3cd4ce71b6bc47a50708d44172ca899e53caa50dfea18f5a3cba`. [CPU/image qualification](https://github.com/kys928/Hephaestus/actions/runs/49358590396): 1783 full CPU, 117 focused, 106 baked tests passed; independent exact anonymous image pull passed. Operator reported the actual Planner roster preflight passed. It is not complete cold tensor verification.

The earlier recorded run completed real Judge and Diagnosis updates and recovered their persisted checkpoints. The Planner actual update is sealed at `sha256:bad20aa6fa09ff57653cb9ee75f8d8fc247915b12ca72cbdf528c08cdfb33178`; full cold comparison and optimizer readback still required. Controller and Evaluator remain pending. The 5/5 anchor traces and 24 branches were recovered. No verified improved population or protected evaluation is claimed.

## Read-only current admission

- [First admission run](https://github.com/kys928/Hephaestus/actions/runs/50516274068) failed closed in the budget parser; no allocation.
- [Funding classification run](https://github.com/kys928/Hephaestus/actions/runs/50516375826) authenticated account shape with no GraphQL error, negative balance and positive current spend; funding gate false. Exact 96 GB SKU available in the approved region; estimated total compute hourly quote with conservative 600 GB container disk allowance $2.78, within cap. Global identity and regional journal read passed. No competing named controller Pods.
- [Previous Pod status run](https://github.com/kys928/Hephaestus/actions/runs/50516492698) repeated the same funding, rate, stock, storage evidence. Prior manual Pod `hp7ewof1mq7c3o` reported EXITED; earlier Pod `uy1vanfa2xicf9` absent. No deletion, start, or change of existing resources. Existing stopped-Pod storage may consume resources; attribution of current spend not established.
- The budget parsing failure is consistent with the provider's negative balance, not a credential failure. Do not waive it, enable autopay, or spend without currently fundable admission. The read-only workflow is preserved in commit `d71ed615e5eecef6e1b98d2d8e523b75df081f61`; no paid workflow was activated.

## Next safe execution gate

Clear the negative account balance and provide sufficient prepaid credit to cover the bounded lease and ongoing spend. Recheck exact quote, region, account, Global mount identity and prior Pod ownership. Do not delete the previous stopped operator Pod without custody and separate authorization. The current legacy automated CTDE controller is bound to an earlier one-use operation; never rerun it. The next autonomous execution must use the exact qualified manual recovery worker behind a newly qualified one-use bounded supervisor with an independent watchdog and automatic exact-Pod termination. The supervisor adaptation has not yet been implemented or qualified. It must preserve the identity and resume flags, verify exact checkpoints and final five-role export, and record independent teardown. Actual full-scale recovery and training remain outstanding. No primary or protected branch changes were made.
