"""Exact no-Global factorial fixture; no real GPU/model files."""
import json,sys,tempfile,os,errno,subprocess
from pathlib import Path
from datetime import datetime,timezone,timedelta
from anvil_posthoc_eval_entry_20261226 import coordinator,canonical,no_global,trace_summary,runtime_paths,ARMS
from anvil_posthoc_eval_controller_20261226 import verify_capability
from anvil_landlock_staging_20261226 import restrict_inference
here=Path(__file__).resolve().parent
src=(here/"anvil_posthoc_split_worker_20261226.py").read_text()
worker=(here/"anvil_posthoc_eval_entry_20261226.py").read_text()
assert src[src.index("def _cuda_diag("):src.index("\ndef early_cuda_probe(")] in worker
assert src[src.index("def runtime_paths():"):src.index("\ndef copy_adapter(")] in worker
assert "from anvil_posthoc_split_worker" not in worker and "SequentialSpecialists" not in worker
assert no_global() is True
if "--shm-guard-child" in sys.argv:
    work=Path(sys.argv[-2]);fixture=Path(sys.argv[-1]);ro,exe=runtime_paths()
    # Host CI Python and candidate path can live outside actual runtime
    # allowlist; imports completed before guard, test only known paths now.
    guard=restrict_inference(work,Path("/dev/shm"),runtime_ro=ro,runtime_exec=exe,require_gpu=False)
    assert guard["global_open_read_write_denied"] and guard["metadata_blocked"]
    for path,flags in ((fixture,os.O_RDONLY),(fixture,os.O_WRONLY),(fixture.parent/"new",os.O_CREAT|os.O_EXCL|os.O_WRONLY)):
        try:fd=os.open(path,flags,0o600)
        except OSError as e:assert e.errno in (errno.EACCES,errno.EPERM),e
        else:os.close(fd);raise AssertionError("guard admitted forbidden /dev/shm path")
    print("SHM_GUARD_FIXTURE=read/write/create denied")
    raise SystemExit(0)
with tempfile.TemporaryDirectory() as work:
    # Offline proof of policy behavior, not a claim that CUDA touched /dev/shm.
    d=Path("/dev/shm")/("anvil-factor-fixture-"+str(os.getpid()));d.mkdir(mode=0o700)
    try:
        fixture=d/"file";fixture.write_text("synthetic");assert fixture.read_text()=="synthetic"
        assert os.path.ismount("/dev/shm")
        subprocess.run([sys.executable,__file__,"--shm-guard-child",work,str(fixture)],check=True)
        assert not (d/"new").exists() and fixture.read_text()=="synthetic"
    finally:fixture.unlink();d.rmdir()
    trace=Path(work)/"trace";trace.write_text('123 openat(AT_FDCWD, "/dev/nvidia-uvm", O_RDWR) = -1 EACCES (Permission denied)\n123 openat(AT_FDCWD, "/workspace-global/private", O_RDONLY) = -1 EACCES (Permission denied)\n123 ioctl(7</dev/nvidiactl>, 0x1234) = -1 EPERM (Operation not permitted)\n')
    summary=trace_summary(trace)
    assert summary["records"]==[{"syscall":"openat","path":"/dev/nvidia-uvm","errno":"EACCES","count":1},{"syscall":"openat","path":None,"errno":"EACCES","count":1},{"syscall":"ioctl","path":"/dev/nvidiactl","errno":"EPERM","count":1}],summary
    assert "private" not in json.dumps(summary)
if "--native-cpu" in sys.argv:
    with tempfile.TemporaryDirectory() as work:
        coordinator(Path(work),datetime.now(timezone.utc)+timedelta(seconds=240))
        raw=(Path(work)/"evidence/result.json").read_bytes()
        doc=json.loads(raw);assert canonical(doc)==raw and verify_capability(doc)
        print("FACTORIAL_CPU_RECEIPT="+json.dumps(doc),flush=True)
        rows=doc["arms"];assert [x["arm"] for x in rows]==list(ARMS)
        assert all(x["status"]=="failed" for x in rows)
        for a in (rows[0],rows[1],rows[3]):
            assert a["diagnostic"]["step"]=="cuda_device_count" and a["diagnostic"]["observed"]["logical_devices"]==0,a
            assert a["driver"] is not None
        for b in (rows[2],rows[4]):assert b["diagnostic"]["step"]=="guard_install",b
print("PASS: exact CUDA helper, actual /dev/shm denial, sanitized failed-syscall trace, bounded no-Global guard factorial")
