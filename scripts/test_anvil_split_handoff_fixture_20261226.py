"""Actual subprocess handoff regression with mocked single-GPU admission.
No actual GPU, no model files; real Landlock on distinct fixture mount."""
import argparse,json,os,sys,tempfile,io,contextlib
from pathlib import Path
from datetime import datetime,timezone,timedelta
from hashlib import sha256
from hephaestus.schemas.anvil_ctde import canonical,digest
from anvil_landlock_staging_20261226 import restrict_staging,restrict_inference,validate_gpu_paths
import anvil_posthoc_eval_entry_20261226 as entry
MOUNT=Path("/dev/shm")
def fail(fn):
    try:fn()
    except PermissionError:return
    raise AssertionError("invalid device roster admitted")
def child(x):
    root=Path(x.root);source=Path(os.environ["ANVIL_FIXTURE_FILE"])
    if x.preflight:
        if os.environ.get("ANVIL_FIXTURE_FAIL")=="1":
            print("ANVIL_EVAL_STAGE=inference_preflight_cuda")
            print("ANVIL_EVAL_CUDA_DIAGNOSTIC="+json.dumps({"step":"cuda_device_count","exception":"PermissionError","errno":13,"path":"/dev/nvidia-uvm","observed":{"logical_devices":0},"hints":["permission denied"]}))
            print("ANVIL_EVAL_EXCEPTION=PermissionError");raise SystemExit(1)
        guard=restrict_inference(root,MOUNT,require_gpu=False)
        fail(lambda:source.read_text())
        devices=validate_gpu_paths(["/dev/nvidia7","/dev/nvidiactl","/dev/nvidia-uvm"])
        guard.update(devices)
        proof={"schema":"anvil.early-cuda-admission.v1","guard":guard,"device":{"fixture":True,"logical_devices":1},"scalar_probe":True,"model_loaded":False}
        (root/"preflight.json").write_bytes(canonical(proof))
        print("ANVIL_EVAL_STAGE=inference_preflight_guard_installed",flush=True)
        print("ANVIL_EVAL_PREFLIGHT_RECEIPT="+digest(proof),flush=True)
    elif x.stage:
        guard=restrict_staging(root,MOUNT)
        assert source.read_text()=="fixture source"
        (root/"local-stage").write_text(source.read_text())
        print("ANVIL_EVAL_STAGE=adapter_stage",flush=True)
        print("ANVIL_EVAL_STAGE=base_stage",flush=True)
        print("ANVIL_EVAL_STAGE=trained_stage",flush=True)
        done={"schema":"anvil.split-staged.v1","guard":guard,"fixture":True}
        path=root/"stage_receipt.json";path.write_bytes(canonical(done))
        assert json.loads(path.read_bytes())==done
        print("ANVIL_EVAL_STAGE=stage_receipt_written",flush=True)
        print("ANVIL_EVAL_STAGE_RECEIPT="+digest(done),flush=True)
    elif x.infer:
        staged=Path(x.staged);done=json.loads((staged/"stage_receipt.json").read_bytes())
        assert digest(done)==x.stage_ref
        early=json.loads(Path(x.preflight_path).read_bytes());assert digest(early)==x.preflight_ref
        guard=restrict_inference(root,MOUNT,runtime_ro=(staged,),require_gpu=False)
        fail(lambda:source.read_text());fail(lambda:(staged/"local-stage").write_text("bad"))
        assert (staged/"local-stage").read_text()=="fixture source"
        print("ANVIL_EVAL_STAGE=inference_guard_installed",flush=True)
        evidence=root/"evidence";evidence.mkdir(mode=0o700)
        for arm in ("original","trained"):
            row={"fixture":arm};packet={"row_ref":digest(row),"row":row};name=packet["row_ref"][7:]+".json"
            (evidence/name).write_bytes(canonical(packet));print("ANVIL_EVAL_ROW="+name,flush=True)
        result=canonical({"fixture":"paired","early":early,"guard":guard})
        (evidence/"result.json").write_bytes(result);print("ANVIL_EVAL_RESULT="+sha256(result).hexdigest(),flush=True)
    else:raise AssertionError("unexpected child mode")
def parent():
    assert validate_gpu_paths(["/dev/nvidia7","/dev/nvidiactl"])["physical_gpu_nodes"]==["/dev/nvidia7"]
    fail(lambda:validate_gpu_paths(["/dev/nvidia0","/dev/nvidia7","/dev/nvidiactl"]))
    fail(lambda:validate_gpu_paths(["/dev/nvidia7"]))
    fail(lambda:validate_gpu_paths(["/dev/nvidia7","/dev/nvidiactl","/dev/random"]))
    assert os.path.ismount(MOUNT)
    d=MOUNT/("anvil-handoff-"+str(os.getpid()));d.mkdir(mode=0o700)
    source=d/"fixture";source.write_text("fixture source")
    os.environ["ANVIL_FIXTURE_FILE"]=str(source)
    original=entry.process;calls=[]
    def runner(args,deadline,on_line):
        calls.append("real-handoff" if "--handoff-only" in args else args[0]);return original(args,deadline,on_line,program=entry.__file__ if "--handoff-only" in args else __file__)
    entry.process=runner
    try:
        with tempfile.TemporaryDirectory() as root:
            # Need 12min logical budget for early probe, fixture returns immediately.
            entry.coordinator(Path(root),datetime.now(timezone.utc)+timedelta(minutes=20))
            assert calls==["--preflight","real-handoff","--stage","--infer"]
            assert len(list((Path(root)/"evidence").glob("*.json")))==3
            assert json.loads((Path(root)/"evidence/result.json").read_bytes())["fixture"]=="paired"
            assert json.loads((Path(root)/"evidence/result.json").read_bytes())["inference_handoff"]["typed_paths_verified"] is True
        calls.clear();os.environ["ANVIL_FIXTURE_FAIL"]="1"
        with tempfile.TemporaryDirectory() as root:
            observed=io.StringIO()
            with contextlib.redirect_stdout(observed):
                try:entry.coordinator(Path(root),datetime.now(timezone.utc)+timedelta(minutes=20))
                except RuntimeError:pass
                else:raise AssertionError("failed preflight admitted staging")
            lines=[ln for ln in observed.getvalue().splitlines() if ln.startswith("ANVIL_EVAL_CUDA_DIAGNOSTIC=")]
            assert len(lines)==1 and json.loads(lines[0].split("=",1)[1])["errno"]==13
            assert calls==["--preflight"]
        assert source.read_text()=="fixture source"
    finally:
        entry.process=original;os.environ.pop("ANVIL_FIXTURE_FAIL",None);os.environ.pop("ANVIL_FIXTURE_FILE",None)
        source.unlink();d.rmdir()
    print("PASS: actual three-child guarded handoff, mocked nonzero physical index, cheap preflight failure blocks all staging")
if __name__=="__main__":
    if len(sys.argv)==1:parent()
    else:
        p=argparse.ArgumentParser();p.add_argument("--root",required=True);p.add_argument("--deadline",required=True);p.add_argument("--preflight",action="store_true");p.add_argument("--stage",action="store_true");p.add_argument("--infer",action="store_true");p.add_argument("--staged");p.add_argument("--stage-ref");p.add_argument("--preflight-path");p.add_argument("--preflight-ref")
        child(p.parse_args())
