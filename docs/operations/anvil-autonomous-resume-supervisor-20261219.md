# Autonomous Anvil resume supervisor — operations-only qualification

This is a new bounded control plane, not a change to the scientific worker.
The task is to resume the already retained December 13–14 population on the
verified immutable image, not to run a new campaign. The read-only admission
and owner authorization are recorded in
[the prior checkpoint](anvil-autonomous-resume-admission-20261219.md).

## Scope

The exact mission is bound in `scripts/anvil_resume_scope.py`. The durable
plan-consumption key is invariant across Git commits and Actions attempts. It
binds the single GPU SKU, live catalog placement policy, 600 GB scratch allocation, existing Global
volume, recovery identity, exact image and source, 2 hour lease, $2.80/hour
and $6 compute ceilings, 360 GB retained export ceiling, and no promotion or
protected evaluation. The price includes a conservative $0.09/hour scratch
disk margin. No balance change itself activates a workflow.

## Control path

- A secretless CPU qualification runs fixture tests, unchanged checkpoint
  recovery and provider ownership tests, public REST create-request schema
  validation, and an independent anonymous pull and offline wrapper check.
- The inactive template `anvil-autonomous-resume-20261219.yml` is never a
  workflow on main. To activate after funding is restored, the owner-scoped
  operations branch requires a single commit adding the byte-identical
  template to `.github/workflows/` and an exact activation record at
  `configs/research/anvil_autonomous_resume_activation_20261219.json`.
  The record includes the frozen scope and scope digest, explicit activation
  authorization, successful exact CPU qualification commit and workflow run
  ID. No other changes may be in that activation commit relative to the
  qualified source. Do not copy a previous paid workflow or execution token.
- One controller and independent watchdog run in separate Actions jobs with
  the existing repository credential injection path and bounded deadlines.
  The watchdog writes a ready record and grants the exact create intent;
  the controller verifies live stock, funding, prices, prior Pods and Global
  identity, and consumes the one-use journal before a single create attempt.
  The regional S3 journal uses its existing verified single-writer semantics;
  it is not a distributed conditional-create consensus service. The fixed
  workflow concurrency group plus immutable scope, current owner actor,
  first-attempt-only activation, and single designated writer are mandatory.
- The allocated resource is checked by exact provider identity, request,
  GPU, mount, disk, image, price and endpoint before starting training.
  The qualified inline HTTPS status adapter trusts only the frozen baked
  image and exact launcher, exposes no arbitrary command and permits one
  authenticated start. The controller checks watchdog liveness before start
  and during training. An uncertain create or start is not repeated.
- The actual worker uses the pinned `anvil-train --run --resume --retain`
  with explicit recovery ID, deadline, rate, cap and region. Existing
  Judge/Diagnosis receipts and sealed Planner identity are preserved.
  Final success requires exact five-role receipts, real update counts,
  strict cold verification, cooperative evidence and export readback;
  private full receipts are content-addressed in the regional journal.
  Only bounded status metadata, result hashes, and terminal summaries go
  into GitHub logs. The independent watchdog rereads the full final receipt,
  verifies its complete contract, and confirms exact-Pod deletion separately.
- A lost create acknowledgement requires continued surveillance until the
  hard deadline even if a list is temporarily empty. Both actors attempt
  exact-owned cleanup. They never delete a prior operator Pod or arbitrary
  resource; a previous non-stopped or ambiguous worker blocks admission.
  No manually operated concurrent writer is allowed for this recovery ID.

## Evidence boundary

CPU tests and the immutable image check cannot establish actual GPU startup,
provider acceptance, Global checkpoint tensor readback, runtime memory peaks,
wall-clock sufficiency, complete controller/evaluator updates or external
provider availability during teardown. A provider outage can defeat any
API-based deletion deadline; unverified cleanup must be reported, not called
success. No guarantee of an invoice cap during an external API outage is made.
No paid activation is authorized by qualification or by replenishing funds.


## December 22 placement repair

The Czech S3 journal endpoint and bucket remain unchanged; they are not a GPU
placement constraint. The pinned manual launcher supports exactly EU-CZ-1,
EUR-IS-1, and EUR-IS-2 (not arbitrary worldwide locations). Admission verifies
the existing Global volume identity and live stock/secure price for those
regions, selecting the lowest admitted rate, then stock and region as tie
breakers. The selected location is frozen in the create request, intent, worker
command and final receipt; controller and independent watchdog recheck that
exact location before creation. No automatic second create or region retry is
permitted after allocation intent.

The authorization scope digest changes, but the original durable allocation
key is preserved to prevent accidental double spending across supervisor
versions. GPU type, budget, lease, image, model recovery and retention are
unchanged. The repair branch is inactive pending fresh exact CPU qualification.
Catalog stock is not a guarantee of placement or a verified Global mount.

## December 22 worldwide placement correction

Activation 51116934356 failed before any allocation; independent watchdog confirmed no owned Pod. Czech stock was unavailable and the Iceland quotes were refused without a diagnostic reason. The worldwide branch explicitly excludes Czech GPU placement at the owner's request, enumerates the authenticated live datacenter catalog and independently requotes the selected Secure Cloud region. The regional journal is unchanged. Price, funding, GPU SKU, budget, lease and legacy one-use allocation key are unchanged. Rejection reasons are limited to safe fixed codes.

The immutable launcher only uses --region as metadata but its parser had three hard-coded values. The versioned gateway verifies the exact baked source Git blob and adapts that one parser choice in memory to the authenticated selected region, preserving the original file, model runtime, recovery ID and all training logic. Qualification exercises the actual pinned image's CPU-only --check in a previously unsupported region; a fresh paid activation still requires the exact successful workflow and explicit authorization. No region is asserted mountable merely because it appears in the catalog; the unchanged launcher requires the live Global mount before training.

## Funded 100-minute recovery

Read-only run 51119025328 confirmed that 100 minutes was funded at current account spend, but 110 and 120 minutes were not. No already-running exact compatible Pod was observed. The owner requested proceeding within the existing maximum authorization. The shortened lease is 6000 seconds, still retaining the 360-second cleanup reserve, 5400-second minimum before allocation, one create, original durable allocation key, $2.80/hour and $6 maximum. The prepaid check now uses the actual lease duration. The unchanged gateway accepts the earlier upper bound but receives only the shorter independently fenced deadline. Reuse the immediately preceding successful independent image qualification only after verifying its run, job and exact unchanged immutable worker/gateway/image bindings. Do not retry if the new live funding or stock check fails. No guarantee that the full remaining scientific workload fits inside this shorter window; retain completed checkpoints and stop at deadline.

## Volatile stock re-selection

Run 51120048570 passed funded worldwide admission but Romania stock disappeared three seconds later at the final regional check. Its independent review confirmed no create attempt or allocation. The successor permits up to four distinct pre-create candidates after a typed placement-unavailable result from the live final check, before any grant message or allocation journal consumption. It never silently substitutes a changed quote, never retries a create, and never reuses a refused watchdog grant. All initial/selected regions still receive fresh price, funding, stock and prior-Pod checks; after selection the independent watchdog binds the exact intent. The 100-minute lease, $6 ceiling, original allocation key and pinned worker remain unchanged.

## Bounded journal grant recovery

Run 51121103441 admitted Iceland and the independent watchdog issued its exact grant; the controller stopped at the grant handshake with a sanitized ClientError. Read-only run 51121502952 observed the grant and no consumed allocation or owned Pod, and the independent final review confirmed no allocation. The exact underlying S3 code was not logged. The successor logs only sanitized error codes/status and retries only classified transient transport/5xx/throttling failures within a 90-second cap and the original minimum-work/startup deadline. An AccessDenied or other permanent failure still refuses allocation. Delayed grants are rechecked against live placement and watchdog before consuming the single-use journal. No paid create is ever retried, no additional budget is authorized.

## Independent candidate refusal without allocation

Run 51122825080 admitted Romania at the controller but stock disappeared at the independent watchdog quote several seconds later. The watchdog confirmed no allocation. The successor uses the existing immutable mailbox slot-0 through slot-3 grant-request/grant keys. It accepts a typed, exact region-specific refusal only before journal consumption, then may propose another distinct candidate inside the original four-attempt budget and 100-minute lease. The watchdog refuses only that slot, not the mission, when live placement is unavailable. Permanent errors, mismatched quotes, stale grants and any allocation without the exact approved grant still fail closed. Only one accepted grant can ever produce one GPU create; no provider create is retried and all prior recovery data remains untouched.
