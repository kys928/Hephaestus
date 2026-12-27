# Hephaestus — engineering walkthrough

**A research-engineering system for running and checking model-development workflows.** It coordinates specialist language-model roles, deterministic approval rules, real training/inference services and durable experiment evidence. The goal is to make the answer to *"what happened, what ran, and can it be verified?"* inspectable rather than depend on an agent's own description.

This page is for engineers evaluating the project. It distinguishes a local safe demonstration, an authentic historical GPU campaign and work that has **not** been proven.

## The engineering problem

Multi-step model development can go wrong even when every individual component appears to work. A proposed experiment can use the wrong data, a training job can fail without a reliable checkpoint, or a model can claim improvement without a valid baseline comparison.

Hephaestus separates **model suggestions** from **permission to act**: specialist roles supply bounded proposals; typed records, deterministic policy, source/checkpoint identity and independent evidence checks govern the workflow. The system can retain a failed attempt rather than silently presenting it as a success.

## From request to evidence

```text
Experiment intent / approved configuration
                  |
         Judge entry + Planner
                  |
      Data acquisition and audit
                  |
       Preprocessor / manifest
                  |
        Training engineer
                  |
      Runtime monitor + records
                  |
     Evaluator + deterministic gates
                  |
          Judge exit / decision
                  |
     Persisted run, lineage, hashes
```

These are **eight control phases**. The original R10 experiment's **45 native operations** are a *different count*; they do not represent 45 agents or 45 global phases.

| Responsibility | Where to inspect |
| --- | --- |
| Orchestration and phase boundaries | [`src/hephaestus/control/`](../src/hephaestus/control/) and [control/governance](architecture/control-and-governance.md) |
| Role adapters and bounded inference | [`src/hephaestus/roles/`](../src/hephaestus/roles/) and [`src/hephaestus/llm/`](../src/hephaestus/llm/) |
| Training and real research composition | [`src/hephaestus/training/`](../src/hephaestus/training/) and [`src/hephaestus/production/`](../src/hephaestus/production/) |
| Evaluation, policy and persistence | [`src/hephaestus/evaluation/`](../src/hephaestus/evaluation/), [`src/hephaestus/policy/`](../src/hephaestus/policy/), [`src/hephaestus/state/`](../src/hephaestus/state/) |

## One verified example: R10 on NVIDIA CUDA

A bounded historical campaign exercised the genuine five frozen specialist-role adapters and training of a **separate target model**. It was executed on an NVIDIA CUDA GPU and verified by a second, separate readback job after the worker Pod had been deleted.

| Check | Recorded result | What that actually establishes |
| --- | --- | --- |
| Native governed operations | **45 / 45** | This scoped campaign completed its recorded execution path |
| Frozen specialist-role inferences | **5 / 5** | Five pinned role adapters produced accepted, schema-conformant CUDA outputs |
| Target-model AdamW/LoRA updates | **96 / 96** | Real training updates happened on the separate target model |
| Independent cold readback | **PASS** | Source, archive, inference and checkpoint/optimizer evidence was cross-checked |

**Evidence:** [R10 original report, limitations and source/checkpoint hashes](evidence/original-cuda45-r10/README.md) · [original GPU execution](https://github.com/kys928/Hephaestus/actions/runs/41059067130) · [independent cold verifier](https://github.com/kys928/Hephaestus/actions/runs/41059339245).

**Do not misread the result:** completed optimizer updates are **not** evidence that the target model became better. The five specialist adapters were trained in an earlier campaign, not by these 96 target-model updates. External historical certification, clean independent held-out behavioral improvement and general autonomous research superiority remain separate open questions. Original private artifacts and some older CI attachments can be restricted or expire; the public report retains content hashes and provenance, but not a promise that every private archive is downloadable by a stranger.

## Inspect without renting a GPU

The repository offers a **separate deterministic local dry-run demo**, useful for checking the *software contracts*, not for reproducing the R10 CUDA result:

```bash
python -m pip install -e ".[test]"
python -m hephaestus.cli.create_demo_state --state-root /tmp/hephaestus-demo-state --run-id demo-run --format json
python -m hephaestus.cli.inspect_run --state-root /tmp/hephaestus-demo-state --run-id demo-run --format json
python -m hephaestus.cli.verify_replay --state-root /tmp/hephaestus-demo-state --run-id demo-run --format json
```

The dry-run records include **references**, not actual trained checkpoint weights. The commands above have been cross-checked against the maintained [safe developer quickstart](operations/developer-quickstart.md); they have **not** been rerun as part of this documentation edit. Use a writable temporary path on your OS. Neither the demo nor this guide authorizes GPU spending, checkpoint promotion, or re-running historical workflows.

## Where the engineering ends today

- **Demonstrated:** typed orchestration, bounded role inference, real scoped training execution, replay/verification and reviewed CPU research paths documented in the [supported-execution guide](operations/supported-execution.md).
- **Not demonstrated by R10:** reliable model-quality improvement over a frozen baseline, general end-to-end autonomy, production-level reliability or arbitrary self-directed code changes.
- **Experimental branches:** open draft PRs may contain additional work, but are **not automatically part of the default `main` branch**. Read their gates and results individually before making claims.
- **Safety:** model roles cannot grant their own compute budget or promote checkpoints. Consult [run-safety](operations/run-safety.md) before operating anything beyond the read-only/demo route.

For a deeper technical map, visit [architecture](architecture/README.md), [scientific evidence](scientific-reports/README.md) and [documentation home](README.md).
