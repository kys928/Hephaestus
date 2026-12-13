"""Manual, explicitly authorized one-round retained training. No provider actions."""
import argparse,json,os,re,sys,uuid,tempfile
from datetime import datetime,timezone,timedelta
from decimal import Decimal
from pathlib import Path
from hephaestus.schemas.anvil_ctde import digest
from hephaestus.training.anvil_sequential import TRAINING_RUNTIME,TRAINING_RUNTIME_REF
from anvil_ctde_training_memory import memory_plan,admit_memory
from anvil_ctde_sequential_models import checkpoint_budget

ROOT=Path(__file__).resolve().parents[1]
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true",help="CPU-only estimate; no model load or storage writes")
    parser.add_argument("--run",action="store_true")
    parser.add_argument("--retain",action="store_true",help="explicitly authorize up to 360 GB persistent checkpoint storage")
    parser.add_argument("--resume",action="store_true",help="recover the operator-approved original campaign")
    parser.add_argument("--recovery-id",help="resume a specific prior manual run; defaults to the saved December 13 run")
    parser.add_argument("--deadline",help="optional operator-selected training deadline")
    parser.add_argument("--rate-usd",type=Decimal)
    parser.add_argument("--max-usd",type=Decimal)
    parser.add_argument("--region",choices=["EU-CZ-1","EUR-IS-1","EUR-IS-2"])
    args=parser.parse_args()
    manifest=json.loads((ROOT/"configs/models/anvil_sequential_model_files.json").read_bytes())
    estimate=memory_plan(manifest,bounded_optimizer=True)
    print("ANVIL_TRAINING_MEMORY_ESTIMATE="+json.dumps(estimate,sort_keys=True),flush=True)
    print("ANVIL_TRAINING_RUNTIME="+json.dumps(TRAINING_RUNTIME,sort_keys=True),flush=True)
    needed=checkpoint_budget(manifest,1)+sum(x["bytes"] for e in manifest.values() for x in e["files"].values())
    print("ANVIL_TRAINING_SCRATCH_REQUIRED_BYTES="+str(needed),flush=True)
    if args.check and not args.run:return
    if not (args.run and args.retain):parser.error("explicit --run --retain required; operator owns Pod lifecycle")
    if args.recovery_id and not args.resume:parser.error("--recovery-id requires --resume")
    now=datetime.now(timezone.utc)
    deadline=datetime.fromisoformat(args.deadline.replace("Z","+00:00")) if args.deadline else None
    if deadline is not None and (deadline.tzinfo is None or deadline<=now):parser.error("future timezone-aware deadline required")
    if args.rate_usd is not None and (not args.rate_usd.is_finite() or args.rate_usd<=0):parser.error("positive finite rate required")
    if args.max_usd is not None:
        if not args.max_usd.is_finite() or args.max_usd<=0 or args.rate_usd is None or deadline is None:
            parser.error("optional budget estimate requires positive rate and deadline")
        if args.rate_usd*Decimal(str((deadline-now).total_seconds()))/3600>args.max_usd:
            parser.error("operator-selected estimated budget exceeded")
    pod=os.environ.get("RUNPOD_POD_ID")
    if not pod:
        hits=[x.split(b"=",1)[1] for x in Path("/proc/1/environ").read_bytes().split(b"\0") if x.startswith(b"RUNPOD_POD_ID=")]
        if len(hits)!=1:raise PermissionError("Pod ID absent")
        pod=hits[0].decode()
    if not re.fullmatch(r"[A-Za-z0-9]{4,40}",pod):raise PermissionError("Pod identity invalid")
    import torch
    from shutil import disk_usage
    if not os.path.ismount("/workspace-global"):raise PermissionError("Global mount absent")
    if disk_usage("/tmp").free<needed:raise RuntimeError("insufficient actual scratch")
    prop=torch.cuda.get_device_properties(0)
    if prop.name!="NVIDIA RTX PRO 6000 Blackwell Server Edition" or torch.cuda.device_count()!=1:raise PermissionError("exact GPU differs")
    from hephaestus.training.anvil_bounded_adamw import host_memory,PROFILE_REF
    mem,available=host_memory()
    admit_memory(estimate,mem,torch.cuda.mem_get_info()[0])
    print("ANVIL_HOST_MEMORY="+json.dumps({"effective_limit_bytes":mem,"available_bytes":available}),flush=True)
    plan=json.loads("{\"schema\":\"anvil.ctde-sequential-worker.v1\",\"sku\":\"NVIDIA RTX PRO 6000 Blackwell Server Edition\",\"campaign\":{\"campaign_id\":\"ctde-manual-fp32-training-20261213-01\",\"seed\":271828,\"epochs\":1,\"episodes_per_role\":1,\"alternatives\":1,\"replay_batch\":1,\"token_budget\":8192,\"turn_budget\":32,\"experiment_budget\":4,\"archive_probability\":0.3,\"critic_mix\":0.25},\"protocol_ref\":\"sha256:0f20e053b83b032f7d4a9b52544aae8d083b58ae81165cd2e1ec67bd9b08ff94\",\"registry_ref\":\"sha256:b48e3bb7cdc7f397cbdfb99384786c0d4b9c81e5ef0d404df6575f5a34a01b7d\",\"model_manifest_ref\":\"sha256:8733d63099a9922863416cf50ad612cc3c3fcafd63404dc8c931f4cf92a63885\",\"train_scenarios_ref\":\"sha256:a1686f8f4a679dac2c659270a2f1c1d0d3501b92e1788b453516af2a51fcc718\",\"replay_refs\":{\"judge\":\"sha256:5175cf51c446e02aed6b4413d2bfadd976047be0dd9d4d9425bdc58760998a70\",\"diagnosis\":\"sha256:5bf7ffd6a3fb234066ba69921d47c8873e82131daf08776f896ed79a64eca7ef\",\"planner\":\"sha256:5ab9b177641e1921879843eed45c60d14ad5974a9339f40fc6cbaf7e19535337\",\"controller\":\"sha256:dafeef5d4a936e246746ef74dcaa252440f4c0d32d801da3e2bcfaf7860069b8\",\"evaluator\":\"sha256:2546acce2568b95aebdb1f0c648059a9aac4940dee36c1441e2fec331237c682\"},\"retention\":{\"mode\":\"retained_one_round\",\"retain_weights\":true,\"retain_optimizer\":true,\"maximum_evidence_bytes\":1500000,\"maximum_export_bytes\":360000000000,\"review_seconds\":600,\"export_reserve_seconds\":1800},\"protected_evaluation\":false,\"production_promotion\":false,\"opportunity_protocol_ref\":\"sha256:bd99b62b5b63d9d70493939206cf908623220fb5b17d6e3b55e0470adaf17eec\"}")
    plan.update(pod_id=pod,deadline=deadline.isoformat() if deadline else None,
                training_runtime_ref=TRAINING_RUNTIME_REF,manual_operator=True,resume=args.resume,optimizer_profile_ref=PROFILE_REF)
    from hephaestus.state.anvil_manual_recovery import LEGACY_ID
    activation=(args.recovery_id or LEGACY_ID) if args.resume else uuid.uuid4().hex+uuid.uuid4().hex[:8]
    if not re.fullmatch(r"[a-f0-9]{40}",activation):parser.error("invalid recovery ID")
    root=Path(tempfile.mkdtemp(prefix="anvil-manual-training-",dir="/tmp"))
    os.environ.update(RUNPOD_POD_ID=pod,ANVIL_LIVE_ACTIVATION=activation)
    for k in ("RUNPOD_API_KEY","RUNPOD_S3_SECRET_ACCESS_KEY","RUNPOD_S3_ACCESS_KEY_ID","GITHUB_TOKEN","HF_TOKEN","ANVIL_POSTGRES_DSN","ANVIL_LIVE_TOKEN","ANVIL_TLS_KEY_B64","ANVIL_TLS_CERT_B64","ANVIL_TELEMETRY_PATH"):
        os.environ.pop(k,None)
    import subprocess
    planfile=root/"plan.json"
    planfile.write_text(json.dumps(plan,sort_keys=True))
    print("MANUAL_TRAINING_SCOPE="+json.dumps({"pod_id":pod,"region_operator_declared":args.region,"deadline":plan["deadline"],"rate_operator_declared":str(args.rate_usd) if args.rate_usd else None,"max_usd":str(args.max_usd) if args.max_usd else None,"scratch":str(root),"activation":activation,"plan_ref":digest(plan),"max_persistent_bytes":360000000000},sort_keys=True),flush=True)
    # A subprocess timeout limits work, not provider billing. The operator owns
    # the externally scheduled termination and independent evidence readback.
    with (root/"training.log").open("xb") as log:
        process=subprocess.Popen([sys.executable,"-u",str(ROOT/"scripts/anvil_ctde_sequential_worker.py"),"--plan",str(planfile),"--expected-plan-ref",digest(plan),"--root",str(root),"--manual-operator"],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,start_new_session=True)
        import threading,signal
        def expire():
            try:os.killpg(process.pid,signal.SIGKILL)
            except ProcessLookupError:pass
        timer=threading.Timer(max(0,(deadline-datetime.now(timezone.utc)).total_seconds()),expire) if deadline else None
        if timer:timer.start()
        try:
            for line in process.stdout:
                log.write(line);log.flush();sys.stdout.buffer.write(line);sys.stdout.buffer.flush()
            return process.wait()
        finally:
            if timer:timer.cancel()
            if process.poll() is None:expire();process.wait()
if __name__=="__main__":raise SystemExit(main())
