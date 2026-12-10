# Frozen original-weight distributed qualification — 2026-12-08

**Engineering PASS; scientific improvement NOT measured.** Activation `c865b35d4cbd9da895d2cebf0463445a78b2642e`, exact CPU-qualified source `51a6a0735954e4dd90802e47cf0174d9715f6457`.

- [Controller](https://github.com/kys928/Hephaestus/actions/runs/48124676157), [independent watchdog](https://github.com/kys928/Hephaestus/actions/runs/48124676072), [CPU qualification](https://github.com/kys928/Hephaestus/actions/runs/48122560282).
- `frozen-result.json` contains the exact JSON values emitted in the two successful job logs, preserving the original numeric lexemes. The retained original result reference is `sha256:788a9b549ad16c5811562563ac5b47d9b12acd54aef347177b2b943f9801a942`. The watchdog independently verified it and cleanup. The enclosing frozen JSON file is not that content-addressed object.
- `telemetry.jsonl` contains all 1,538 canonical sanitized events (237,866 bytes), recovered from controller logs. 92 off-Pod chunks, final drain complete, zero poll/retention errors, no queue gap. Last chunk ref `sha256:6cd6c76bedce4275091a6315550836c1066dbfeee213cdf8fec06130b8f241c7`.

## Measurements

| Measurement | Result |
|---|---:|
| GPU roster | 2 x A100 SXM4 80 GB, NCCL, CUDA 12.8 |
| Diagnosis trainable language parameters | 3,429,006,336 |
| Trainable shard per GPU | 1,714,503,168 |
| Actual optimizer updates | 1 |
| Active payload staged and source hash verified | 25,602,848,544 bytes, 26 files, 8 CPU workers |
| Staging time | 152.012 s |
| Diagnosis peak allocated per GPU | 33,843,775,488 bytes |
| Planner peak allocated per GPU | 15,877,433,856 bytes |
| Diagnosis masked likelihood discrepancy / limit | 0.08864515642396498 / 0.118 |
| Planner masked likelihood discrepancy / limit | 0.06261180239918929 / 0.206 |
| Rank rollout discrepancy | 0 |
| Diagnosis pre-step gradient norm / clipping threshold | 2443.971923828125 / 1 |
| Pre-step role NLL | 0.00010277894762111828 |
| Pre-step teacher KL | 0 |
| Cooperative objective / total objective | -0.22879260778427124 / -0.22874121831046068 |
| Checkpoint listed payload | 44,443,066,576 bytes |
| Actual shard changes | both ranks |
| Weight restoration | exact |
| Controller duration | 592.775725 s |
| Quoted hourly rate | USD 4.40 |
| Estimated upper compute/scratch cost using controller duration | USD 0.725 (not an invoice) |

The Diagnosis base was pretrained Ministral-3-3B-Reasoning-2512 with its certified adapter merged; vision/projector frozen. One AdamW step at 1e-6, one fixture rollout with assigned advantage 0.25 (not scientific reward), one admitted replay example. Planner was frozen. Both valid responses precede the update. The changed shard digests and recovery challenge establish actual weight modification and checkpoint recovery, not accuracy gains or retention. The gradient norm merits monitoring; no trend can be inferred from one step.

The updated checkpoint was intentionally deleted after recovery. No post-update assessment or durable tensor payload exists for retrospective measurement. Original weights, protected evaluation, and acceptance criteria remain unchanged. The three unused specialist bases were admitted only by historical acquisition receipt, not fresh payload verification. Current evidence must not be used to claim full-population readiness or cooperation-specific improvement.

The log-derived copies above are frozen engineering evidence, not a replacement for the original content-addressed receipts or independent final evaluation. No new paid resource created.
