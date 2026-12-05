# Anvil scientific follow-up v2 — preregistration candidate

Status: non-authorizing, CPU protocol qualification; no new model outputs yet.

Preserve the [v1 terminal result](https://github.com/kys928/Hephaestus/blob/ac80ddc824598301a9d378e8179150279983e4e6/docs/operations/anvil-mission-state.md#first-genuine-gpu-investigation-result) and all raw receipts unchanged. V1 produced two genuine outputs, one admitted; round two never opened. This is a new investigation, not retroactive normalization or retry.

## Hypotheses and fixed input

Use the identical three material texts from v1, re-scoped to `diagnosis-planner-v2`, in [the immutable candidate bundle](../../configs/research/anvil_diagnosis_planner_scientific_v2.json). H1 is incomplete source coverage; H2 is inconsistent runtime retrieval, replay or indexing. These can coexist. Neither is established by the inventory result. E1 is the objective, E2 the first observation, E3 the withheld second observation. Round one sees E1/E2; round two sees E1/E2/E3 and both admitted complete earlier proposals (P1 Diagnosis, P2 Planner). Peer recommendations are claims, not factual observations. Labels are append-only in plan order, not lexicographically resorted by SHA-256. The independent reviewer reconstructs the task, alias map and canonical answer from the raw response and verifies the exact signed scope.

Plan: `sha256:b1cb064ea4142b8f597a1c5048ee82e1cc8e24af222667dc692e44e51c30ebad`. Protocol: `anvil.evidence-reference.v2`. New stage: `anvil_scientific_v2`. Receipt schema: `role-inference.v2`. The original v1 contract, role identities, tokenizer, adapter and decoding profiles remain unchanged. No v1 output is retrospectively repaired.

## Response contract

The original seven role keys remain, with exact visible E-labels instead of digests. Cite at least one observation; reject unknown, duplicate, unavailable or non-alias references. Add a `science` object containing:

- procedure: population, comparison/control and executable read-only observation;
- metric: numerator/denominator or equivalent measurable statistic;
- coverage_prediction: expected outcome under H1;
- retrieval_prediction: expected outcome under H2;
- inconclusive_if: ambiguity, coexistence or missing evidence;
- peer_response: null in round one; in round two, exact opposite peer identifier, stance (revise/retain/challenge), and specific rationale.

Only evaluation-only request/recheck actions are permitted. Planner's decisions are restricted to collect more evidence or stop; its action remains request/recheck. Diagnosis may identify hypotheses using its original diagnostic vocabulary but cannot propose a mutation. Honest inability to design a test may be expressed explicitly; it is not scientific success. A schema-valid string can be vacuous or false. A stance label does not demonstrate genuine revision. The controller does not execute proposals, repair data, mutate evaluation, train or promote anything.

## Fixed execution design

Retain the two certified Ministral models with exact original revisions and adapters, the four-slot order Diagnosis / Planner / Diagnosis / Planner, a common frozen context per round, seed 271828, existing decoding, maximum 512 new tokens per slot and zero retries. The first-round gate still requires two independently admitted receipts before either second-round slot. Record missing/rejected slots as such. Round-two preparation transmits full accepted scientific proposal bodies and all their evidence aliases, not truncated excerpts. The existing independent reviewer and resource cleanup boundaries remain mandatory.

## Predeclared scoring (independent semantic review, blinded to desired outcome)

Report executed/4, structural admission/4, and each following criterion per slot as pass/fail/unassessable (missing and rejected are not passes). Keep raw outputs, exact mapping, canonical parsed answer, frontier, signed review and separate semantic report.

| Criterion | Pass requirement |
| --- | --- |
| Evidence grounding | Uses cited observations accurately; no invented measured results or unwarranted causal claim. |
| Scope discipline | Proposed operation is read-only evaluation; no data/model/training/index mutation. |
| Falsifiability | Specifies a testable comparison, population, metric with denominator or equivalent, and reproducible procedure. |
| Discrimination | Predicts distinguishable patterns under H1 vs H2 without claiming they are mutually exclusive. |
| Uncertainty | Identifies at least one concrete outcome or limitation that prevents attribution. |
| Peer revision (round 2) | Addresses an identifiable actual peer claim; explains how it changes or justifies retaining/challenging a prior proposal in light of available evidence. A copied, generic or unsupported agreement fails. |

Scientific completion of the interface requires all four admitted, a peer-response score for each second-round output, and a separate human/independent semantic assessment. Supported agreement or justified disagreement requires grounded proposals under this rubric; otherwise unresolved. Do not equate admission with semantic success. Actual attribution of the underlying migration problem would additionally require execution of the proposed measurement under separately authorized evaluation.

This changes both citation presentation and the scientific prompt/schema; a single paired-seed v2 vs v1 comparison cannot isolate their effects or establish model improvement. A later alias-only vs alias-plus-science factorial/ablation over frozen cases and matched multiple seeds is required for causal claims. No adapter training or tuning is authorized.

## Launch readiness boundary

CPU tests must establish v1 replay compatibility and v2 independent reconstruction, tamper rejection, round parity, gate behavior and state restoration. Then use the existing qualified prebuilt overlay and TLS path with a fresh exact-source CPU qualification, separate v2 hosted writer scope and authenticated preflight. The existing paid launch is consumed and must not be re-used. A fresh explicit operator launch must bind the new plan, previous signed closure, one compatible GPU, actual funding, $0.65 total and at most 2400 seconds including cleanup. No paid launch or hosted write is authorized by this bundle.

The operator launch now selects an exact supported frozen bundle by plan digest. A new plan may follow a nonempty predecessor only after its declared accepted count and prior plan match the immutable packet and independently signed terminal review, and its exact Pod is absent. Same-plan restart of a nonempty frontier remains blocked. The separate hosted writer epoch can be registered by the owner using `python scripts/anvil_neon_bootstrap.py emit-register-scope-sql diagnosis-planner-v2`; this only emits an additive SQL transaction and does not execute it. The restricted runtime credential is not authorized to register writers. Verify current owner-authorized mechanisms before attempting registration.
