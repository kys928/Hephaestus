"""No paid work. Pin exact already-qualified CUDA admission helper and compare
actual native and guarded CPU arms as a fail-closed hardware-absent fixture."""
import json,sys,tempfile
from pathlib import Path
from datetime import datetime,timezone,timedelta
from anvil_posthoc_eval_entry_20261226 import coordinator,canonical,no_global
from anvil_posthoc_eval_controller_20261226 import verify_capability
here=Path(__file__).resolve().parent
src=(here/"anvil_posthoc_split_worker_20261226.py").read_text()
worker=(here/"anvil_posthoc_eval_entry_20261226.py").read_text()
assert src[src.index("def _cuda_diag("):src.index("\ndef early_cuda_probe(")] in worker
assert src[src.index("def runtime_paths():"):src.index("\ndef copy_adapter(")] in worker
assert "from anvil_posthoc_split_worker" not in worker and "SequentialSpecialists" not in worker
assert no_global() is True
if "--native-cpu" in sys.argv:
    with tempfile.TemporaryDirectory() as work:
        coordinator(Path(work),datetime.now(timezone.utc)+timedelta(seconds=150))
        raw=(Path(work)/"evidence/result.json").read_bytes()
        doc=json.loads(raw);assert canonical(doc)==raw and verify_capability(doc)
        print("SCALAR_CPU_RECEIPT="+json.dumps(doc),flush=True)
        a,b=doc["arms"];assert a["status"]==b["status"]=="failed"
        assert a["diagnostic"]["step"]=="cuda_device_count" and a["diagnostic"]["observed"]["logical_devices"]==0,a
        assert b["diagnostic"]["step"]=="guard_install",b
print("PASS: exact CUDA helper and runtime paths, native/guarded no-Global worker, bounded private diagnostic packet")
