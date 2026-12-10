# Judge full-sequence replay repair candidate — 2026-12-10

Status: CPU candidate, not qualified on CUDA. No fresh paid authorization.

Source: failed run [48596355496](https://github.com/kys928/Hephaestus/actions/runs/48596355496), activation 42385e3e35f807b847d75b9f7993fbfaa7b23c56. Controller 149329974199 reported a CUDA OutOfMemoryError at logprob / _rollout_step / Phi3 linear forward, no returned result, baked setup verified, cleanup true. Independent watchdog 149329973505 recorded cleanup true for qrppusz3r2jqvy. Scope consumed. No likelihood values recovered.

The diagnostic ran uncheckpointed alternatives before production and discarded intermediate rows. Repeated uncached BF16 conversions of FP32 trainable weights can be retained by autograd. This is a plausible contributor, not proof of the failing allocation. CPU PyTorch 2.10.0 miniature linear test retained 2/8/32/64 MiB after 1/4/16/32 forwards, versus 2 MiB throughout with one shared cached context; at 32 forwards the relative gradient difference was 1.5625%. The shared-cache variant is not adopted.

Changes: select target rows before FP32 conversion while preserving every input token; native logits_to_keep is opt-in, explicit, shape-checked and unavailable without declared model support. Exact per-token cached/full no-grad comparison restores prior mode. CUDA mixed-precision differentiable cached replay fails closed pending memory-bounded gradient qualification. No likelihood tolerance, model, data, training objective, checkpoint identity, or protected evaluation change.

Remaining: run pinned CPU CI; add exact Phi-4 CPU FP32 reference and GPU per-token comparison; independently qualify native output selection and gradients against the original full logits implementation; redesign diagnostic with independent phase receipts and memory counters, remove unsafe alternate gradient path or implement proven recomputation; reconcile the latest consumed receipt into a new one-shot source before any new paid qualification. Baked image still contains old actor code; a reviewed rebuilt runtime and exact image admission are required. No training/promotion authorized.

## CPU candidate gate and next qualification

Run 48608730023: 1639 passed, 24 skipped, 9 warnings; integrity 49 passed. The two integration-branch-only readiness jobs were skipped. This is not the four-job launch admission.

Next predeclared check: pinned Torch 2.8.0 and Transformers 5.6.2, randomly initialized miniature Phi3ForCausalLM, eager and SDPA attention, masked likelihood and all parameter gradients vs uncheckpointed original FP32 objective. Both default and opt-in native selected logits are checked with layer checkpointing; cached/full no-grad per-token differences must be <= 1e-5 on this fixture. Gradient comparisons use rtol 5e-5, atol 2e-6. These are fixture-specific regression tolerances, not revised production acceptance criteria. No actual Phi-4 weights or CUDA are used. A failure is a blocking result, not a reason to loosen criteria.

## Phi fixture gate and inactive v2 worker

Run 48620495012: full CPU regression 1641 passed, 24 skipped, 9 warnings; integrity 49 passed; dedicated pinned Phi tests 8 passed. Eager/SDPA with default/native logits each max per-token absolute difference 2.384185791015625e-7. All fixture gradient checks passed. Integration-only readiness jobs skipped.

The inactive v2 worker draft emits bounded numeric receipts before and after each phase, including allocated/reserved/peak/free GPU bytes and token log-likelihood terms without token IDs. It omits uncheckpointed gradient and differentiable cached probes. It performs the default checkpointed gradient path before native selection. It returns partial receipts on worker failure or timeout. CPU tests validate receipt ordering, bounds, arithmetic and incomplete prefixes. This is not yet a launchable workflow: controller-side envelope verification, authenticated receipt persistence, exact source/image rebuild and new custody/approval are mandatory. The historical v1 controller and worker are unchanged.

## V2 controller and prior OOM evidence

Run 48623183314: 1646 passed, 24 skipped, 9 warnings; integrity 49 passed; pinned numerical tests 8 passed. Integration-only gates skipped.

The inactive controller helper independently validates the full/partial envelope, phase ordering, sample linkage, likelihood arithmetic, gradient verdicts and phase peak summary. It binds validated evidence to the exact consumed intent and Pod and writes immutable mailbox telemetry-000000 with readback before returning a verdict. Partial results remain nonqualifying even if the default backward completed. Worker sample evidence now precedes phase receipts; the aggregate peak is the maximum measured phase peak, not the last phase after reset. Prior OOM controller/watchdog JSON was extracted from authentic workflow logs, not synthesized; live mailbox equality and provider 404 must still be checked in a future read-only admission. No active GPU workflow or approval exists on this branch. Hard termination or transport loss can still prevent returning partial stdout; this is not durable streaming telemetry. Exact certified adapter admission, new pinned image, orchestrator wiring, live custody and fresh approval remain prerequisites.

## Controller gate and exact-image qualification

Run 48625569787: 1658 passed, 24 skipped, 9 warnings; integrity 49 passed; pinned numerical tests 8 passed. Integration-only readiness jobs skipped.

The controller now checks the exact immutable certified Judge adapter digest, and the post-allocation orchestration helper validates consumed intent, provider identity callback, exact baked setup, bounded deadlines, validated receipt retention and mandatory cleanup. Tests use only fixtures. The isolated repair branch CI builds a new source-pinned image using the previously qualified base and hash-checked overlay, executes baked-runtime smoke and 13 numeric/diagnostic tests offline, then publishes a uniquely source-tagged image and performs an anonymous digest-pinned pull from a separate runner. Publication is a CPU-only candidate artifact, not activation. Historical image and production launch paths are unchanged. No paid workflow activated. Future activation must wire the helper into the one-use controller/watchdog, admit the new exact image receipt and reconcile authentic prior custody, then obtain fresh approval.

## Candidate image and final inactive admission

Image build run 48627582165: full CPU regression 1661 passed, 24 skipped, 9 warnings; integrity 49 passed; pinned Phi tests 8 passed; 13 offline baked tests passed. Image published with digest sha256:071b0b1d1685968d9830d01019f3e9f3ba278c5a336b0da021d241502c474ce6, AMD64 sha256:e94933dfd51f391b5b4c8a6f2895445e88052cc11ca06ee4a7f7ad3c2f1ce8e3. Independent pull still running at initial observation. Source 3b85e45ec0a6c8f779c37e8f41fa84541eca3f2e.

Separate admission branch preserves the baked source paths and original worker bytes, avoiding unnecessary rebuilds. Inactive V2 template/controller retains prior historical custody with original pins, adds the OOM custody gate, verifies exact successful image-build and independent-pull jobs, requires new exact CPU admission, two-file activation and fresh explicit authorization. Controller retains the validated envelope before returning any verdict; cleanup and independent watchdog remain mandatory. No training, promotion, GPU allocation or protected evaluation. Proposed ceiling remains $0.70 / 900 seconds, but is not authorized by this source.
