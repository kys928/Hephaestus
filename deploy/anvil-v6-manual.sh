#!/usr/bin/env bash
# Manual diagnostic only. This timeout does not terminate provider billing.
set -euo pipefail
export PYTHONPATH=/opt/anvil-runtime/source/src:/opt/anvil-runtime/source/scripts:/opt/anvil-runtime/overlay
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
cd /tmp
python - <<'PY'
import hashlib,json
from pathlib import Path
from hephaestus.research.anvil_judge_length_coverage import frozen_opportunities
root=Path("/opt/anvil-runtime")
assert hashlib.sha256((root/"runtime.json").read_bytes()).hexdigest()=="5b012c0e4f995e777737420eb0f41c683a9781558e4ba66f04fb59fdd8bc9682"
assert len(frozen_opportunities())==24
worker=Path("/opt/anvil-manual/worker.py").read_bytes()
assert hashlib.sha1(b"blob "+str(len(worker)).encode()+b"\x00"+worker).hexdigest()=="403425e2bd58d69727bc6fc1552e3e015eb73cbb"
print("ANVIL_MANUAL_INPUTS_VERIFIED=24",flush=True)
PY
if [[ "${1:-}" == "--check" && "$#" == 1 ]]; then exit 0; fi
if [[ "$#" != 0 ]]; then echo "Usage: anvil-v6 [--check]" >&2; exit 2; fi
mountpoint -q /workspace-global || { echo "Global Volume must be mounted at /workspace-global" >&2; exit 1; }
# The SSH environment may omit Runpod-injected identity. Recover only this ID.
if [[ -z "${RUNPOD_POD_ID:-}" ]]; then
  RUNPOD_POD_ID="$(python - <<'PY'
from pathlib import Path
import re
items=Path("/proc/1/environ").read_bytes().split(b"\0")
hits=[x.split(b"=",1)[1] for x in items if x.startswith(b"RUNPOD_POD_ID=")]
assert len(hits)==1 and re.fullmatch(rb"[A-Za-z0-9_-]{6,100}",hits[0]),"Pod ID missing"
print(hits[0].decode())
PY
)"
fi
export RUNPOD_POD_ID
# One invocation per container; never automatically repeat a scientific run.
mkdir -m 700 /tmp/anvil-v6-once || { echo "This container already attempted V6; retain evidence." >&2; exit 1; }
export ANVIL_DEADLINE_UTC="$(date -u -d '+10 minutes' --iso-8601=seconds)"
unset RUNPOD_API_KEY RUNPOD_S3_ACCESS_KEY_ID RUNPOD_S3_SECRET_ACCESS_KEY HF_TOKEN GITHUB_TOKEN ANVIL_POSTGRES_DSN ANVIL_LIVE_TOKEN ANVIL_TLS_KEY_B64 ANVIL_TLS_CERT_B64 ANVIL_TELEMETRY_PATH
echo "Manual V6 diagnostic only. Terminate Pod externally after copying /tmp/anvil-v6.log."
timeout --kill-after=10s 600s python -u /opt/anvil-manual/worker.py --probe 2>&1 | tee /tmp/anvil-v6.log
