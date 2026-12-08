"""Exercise the actual baked setup operation in the finished image, no GPU/network."""
import os,json,time,tempfile
from pathlib import Path
from datetime import datetime,timedelta,timezone
from hashlib import sha256
from anvil_live_pod_gateway import Gateway,command_executor,telemetry_batch
image=Path("/opt/anvil-runtime")
raw=(image/"runtime.json").read_bytes()
manifest=json.loads(raw)
deadline=datetime.now(timezone.utc)+timedelta(seconds=150)
os.environ.update(ANVIL_PREBUILT_RUNTIME="1",ANVIL_SETUP_DEADLINE_UTC=deadline.isoformat(),
    ANVIL_CTDE_QUALIFICATION="sequential-runtime-v1")
with tempfile.TemporaryDirectory() as work:
    root=Path(work);telemetry=root/"telemetry.jsonl";telemetry.touch()
    os.environ["ANVIL_TELEMETRY_PATH"]=str(telemetry)
    receipt={"source_sha256":manifest["source_sha256"],"lock_sha256":manifest["lock_sha256"],
        "setup_payload_sha256":sha256(raw).hexdigest()}
    gateway=Gateway(root,"a"*64,deadline,command_executor(root,deadline,
        receipt["source_sha256"],receipt["lock_sha256"],receipt["setup_payload_sha256"]))
    start=time.monotonic()
    assert gateway.start("setup",b"{}")
    assert not gateway.start("setup",b"{}")
    while datetime.now(timezone.utc)<deadline:
        result=gateway.status("setup")
        if result["status"] in ("complete","failed"):break
        time.sleep(.2)
    assert result=={"status":"complete","result":receipt},result
    assert (root/"source").resolve()==image/"source"
    assert (root/"overlay").resolve()==image/"overlay"
    events=telemetry_batch(telemetry,0)["events"]
    stages=[e["stage"] for e in events if e["kind"]=="stage"]
    assert stages==["setup","setup_manifest_verified","setup_assets_linked","setup_environment_imports","setup_ready"],stages
    assert json.loads((root/"setup-progress.json").read_bytes())=={"progress":4}
    print("CTDE_BAKED_SETUP_SMOKE="+json.dumps({"setup_bytes":2,"stages":stages,
        "elapsed_seconds":round(time.monotonic()-start,3),"offline":True,"gpu_used":False,
        "duplicate_post_rejected":True,"manifest_sha256":receipt["setup_payload_sha256"]}),flush=True)
