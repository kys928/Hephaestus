"""INACTIVE V4 Judge FP32 joint-backward qualification. No optimizer or checkpoint writes."""
import json, os, sys, subprocess, re, traceback
from datetime import datetime, timezone
from pathlib import Path
from hashlib import sha256
from shutil import disk_usage
from tempfile import TemporaryDirectory

IMAGE_ROOT = Path("/opt/anvil-runtime")
SOURCE = IMAGE_ROOT / "source"
ROLE = "judge"
REGISTRY_REF = "sha256:b48e3bb7cdc7f397cbdfb99384786c0d4b9c81e5ef0d404df6575f5a34a01b7d"
MANIFEST_REF = "sha256:8733d63099a9922863416cf50ad612cc3c3fcafd63404dc8c931f4cf92a63885"
SKU = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
GLOBAL = "cmw51pjsk000007l9a0mv1jga"
ROLE_BYTES = 7693941682
ROLE_FILES = 11

def now():
    return datetime.now(timezone.utc)

def emit_probe_stage(telemetry_emit, name):
    # The historical baked telemetry schema has no "global_mount" stage.
    # Preserve the diagnostic label on stdout, but use the existing readback
    # vocabulary on the authenticated telemetry stream.
    label = "acquired_cache_readback" if name == "global_mount" else name
    print("ANVIL_WORKER_STAGE=" + name, flush=True)
    telemetry_emit("stage", rank=0, stage=label)

def likelihood_result(value,old,tokens):
    from math import isfinite
    if type(tokens) is not int or tokens<1 or not isfinite(old) or old>1e-5:
        raise ValueError("invalid retained sample likelihood")
    finite=isfinite(value);delta=abs(value-old) if finite else None
    tolerance=max(.1,.002*tokens)
    return {"logprob":value if finite else None,"absolute_delta":delta,
            "within_tolerance":finite and delta<=tolerance}

def stage_judge_snapshot(entry,cache,volume,deadline,progress=lambda **_:None):
    """Reuse the actual training worker's canonical acquired/priority routing,
    source hash verification, and offline index checks for Judge alone.
    The caller first admits the exact full manifest and historical receipt.
    """
    from anvil_ctde_sequential_stage import _copy_cached_population
    expected_bytes=sum(item["bytes"] for item in entry["files"].values())
    expected_files=len(entry["files"])
    receipt=_copy_cached_population({"judge":entry},cache,volume=volume,deadline=deadline,
        progress=progress,workers=8,expected_bytes=expected_bytes,expected_files=expected_files)
    if (receipt["payload_bytes"]!=expected_bytes or receipt["files"]!=expected_files
        or receipt["source_sha256_verified_during_copy"] is not True
        or receipt["local_index_verified"] is not True):
        raise PermissionError("Judge staging evidence differs")
    # The internal five-role helper labels its receipt with the full ROLES set;
    # never reuse that metadata as evidence of other specialists in this probe.
    return receipt["payload_bytes"],receipt["files"]

def probe():
    sys.path[:0] = [str(SOURCE / "scripts"), str(SOURCE / "src"), str(IMAGE_ROOT / "overlay")]
    import torch
    from hephaestus.schemas.anvil_ctde import digest
    from hephaestus.llm.anvil_likelihood_diagnostics import memory_snapshot
    from hephaestus.llm.anvil_judge_fp32_candidate import PROFILE_REF,sample_judge,qualify_joint_backward
    from hephaestus.llm.anvil_judge_fp32_receipts import emit_phase,collect_fp32
    from hephaestus.providers.runpod.global_volume import GlobalVolumeConfig, global_role_archive_source
    from hephaestus.production.original_cuda_identity import verified_original_roles
    from hephaestus.production.anvil_ctde import load_certified_actor
    from anvil_ctde_active_cache import historical_acquisition
    from hephaestus.training.anvil_sequential import checkpoint_layers
    from hephaestus.llm.anvil_ctde_prompt_date import freeze_sequential_template
    from hephaestus.research.anvil_role_opportunity import prepare_opportunity
    from hephaestus.research.anvil_scenarios import generate
    from hephaestus.research.anvil_curriculum import AdaptiveCurriculum
    from hephaestus.training.anvil_ctde import slot_seed
    from hephaestus.schemas.anvil_ctde import MAX_NEW_TOKENS
    from hephaestus.training.anvil_role_replay import OriginalRoleReplay
    from dataclasses import asdict
    import gc, math
    from anvil_live_pod_gateway import telemetry_emit
    def stage(name):
        emit_probe_stage(telemetry_emit, name)
    deadline = datetime.fromisoformat(os.environ["ANVIL_DEADLINE_UTC"])
    def fence():
        if now() >= deadline:
            raise TimeoutError("GPU startup probe deadline")
    if any(k in os.environ for k in ("RUNPOD_API_KEY","RUNPOD_S3_ACCESS_KEY_ID","RUNPOD_S3_SECRET_ACCESS_KEY","HF_TOKEN","GITHUB_TOKEN","ANVIL_POSTGRES_DSN","ANVIL_LIVE_TOKEN","ANVIL_TLS_KEY_B64")):
        raise PermissionError("unexpected control-plane credential")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    stage("cuda_probe"); fence()
    if (torch.__version__ != "2.8.0+cu128" or torch.version.cuda != "12.8"
        or not torch.cuda.is_available() or torch.cuda.device_count() != 1
        or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("pinned CUDA environment differs")
    prop = torch.cuda.get_device_properties(0)
    if prop.name != SKU or prop.total_memory < 90*1024**3 or (prop.major, prop.minor) != (12,0):
        raise PermissionError("exact Blackwell GPU differs")
    sample = torch.ones((16,16), device="cuda:0", dtype=torch.bfloat16)
    with torch.inference_mode():
        product = sample @ sample
    torch.cuda.synchronize(0)
    if product.device.type != "cuda" or product.dtype != torch.bfloat16 or not (product == 16).all().item():
        raise RuntimeError("BF16 CUDA arithmetic differs")
    del sample, product
    stage("global_mount"); fence()
    volume = GlobalVolumeConfig(GLOBAL)
    if not os.path.ismount(volume.mount_path):
        raise PermissionError("Global Volume mount absent")
    historical_acquisition(volume)
    stage("model_manifest"); fence()
    manifest = json.loads((SOURCE / "configs/models/anvil_sequential_model_files.json").read_bytes())
    if digest(manifest) != MANIFEST_REF:
        raise PermissionError("model manifest differs")
    stack, contract = verified_original_roles(REGISTRY_REF)
    spec = stack.resolve(ROLE)
    entry = manifest[ROLE]
    files = entry["files"]
    if (entry["model_id"] != spec.model_id or entry["revision"] != spec.revision
        or len(files) != ROLE_FILES or sum(item["bytes"] for item in files.values()) != ROLE_BYTES):
        raise PermissionError("representative role manifest differs")
    host = int(next(l.split()[1] for l in Path("/proc/meminfo").read_text().splitlines() if l.startswith("MemTotal:"))) * 1024
    cgroup = Path("/sys/fs/cgroup/memory.max")
    if cgroup.is_file() and cgroup.read_text().strip() != "max":
        host = min(host, int(cgroup.read_text().strip()))
    if host < 128*1024**3: raise RuntimeError("insufficient host RAM")
    with TemporaryDirectory(prefix="anvil-gpu-startup-", dir="/tmp") as work:
        root = Path(work)
        free = disk_usage(root).free
        if root.resolve() != root or root.is_relative_to(volume.mount_path) or free < ROLE_BYTES + 1_000_000_000:
            raise PermissionError("private scratch unavailable")
        cache = root / "base-cache"
        stage("model_staging")
        copied,staged_files=stage_judge_snapshot(entry,cache,volume,deadline,
            progress=lambda **row:telemetry_emit("cache",rank=0,stage="model_staging",**row))
        fence();stage("model_manifest")
        if copied!=ROLE_BYTES or staged_files!=ROLE_FILES:raise ValueError("Judge staging incomplete")
        stage("judge_load"); fence()
        torch.cuda.reset_peak_memory_stats(0)
        torch.manual_seed(271828);torch.set_num_threads(2)
        args=dict(registry_ref=REGISTRY_REF,adapter_source=global_role_archive_source(volume,stack),
                  bucket=GLOBAL,adapter_cache=root/"adapters",hf_cache=cache,device="cuda:0",reference_device=None)
        def load(training=False):
            fence()
            a=load_certified_actor(ROLE,**args,update_mode="full")
            freeze_sequential_template(ROLE,a.tokenizer)
            for name,p in a.model.named_parameters():
                p.requires_grad_(training and "vision_tower" not in name and "multi_modal_projector" not in name)
            a.autocast_bf16=True;a.model.eval()
            if any(p.device.type!="cuda" for p in a.model.parameters()):raise RuntimeError("non-CUDA Judge")
            return a
        # Exact deterministic first anchor scenario and seed from the failed campaign.
        # This is a new sample, not a reconstruction of an unretained token trace.
        specs=[s for s in generate() if s.split=="train"]
        if digest([s.identity for s in specs])!="sha256:a1686f8f4a679dac2c659270a2f1c1d0d3501b92e1788b453516af2a51fcc718":
            raise PermissionError("admitted train corpus differs")
        # Frozen roster: two distinct admitted train scenarios, three declared
        # training seeds each. No forced continuation or post-hoc filtering.
        roster=sorted(specs,key=lambda s:s.identity)[:2]
        if len(roster)!=2 or roster[0].identity==roster[1].identity:raise PermissionError("roster differs")
        actor=load()
        identity=actor.identity.checkpoint_ref
        parameter_count=sum(p.numel() for p in actor.model.parameters())
        from time import monotonic
        def run(name,fn):
            fence();gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
            emit_phase(name,"started",memory_snapshot(torch));at=monotonic()
            value=fn()
            emit_phase(name,"completed",memory_snapshot(torch),data=value,seconds=monotonic()-at)
            return value
        records=[]
        def sample_batch():
            details=[]
            for spec0 in roster:
                ep,prefix=prepare_opportunity(spec0,"judge")
                obs=ep.observation()
                for seed in (271828,314159,161803):
                    fence()
                    effective=slot_seed(seed,"judge",ep.visits["judge"])
                    bound=sample_judge(actor,obs,effective,MAX_NEW_TOKENS)
                    s=bound.sample
                    records.append((obs,bound,1. if len(records)%2==0 else -1.))
                    details.append(dict(scenario_ref=spec0.identity,prefix_ref=prefix["prefix_state_ref"],
                        seed=effective,sample_ref=digest(dict(profile_ref=bound.profile_ref,sample=asdict(s))),
                        prompt_tokens=len(s.prompt_ids),tokens=s.tokens,finish=s.finish,
                        old_logprob=s.old_logprob,profile_ref=bound.profile_ref))
            return dict(samples=details,cap=MAX_NEW_TOKENS)
        stage("judge_rollout")
        samples=run("rollout",sample_batch)
        del actor;gc.collect();torch.cuda.empty_cache()
        stage("judge_load")
        actor=load(training=True)
        if actor.identity.checkpoint_ref!=identity:raise PermissionError("cold Judge identity differs")
        stage("judge_likelihood")
        replay=OriginalRoleReplay(SOURCE,ROLE,contract,actor.tokenizer)
        if replay.manifest_ref!="sha256:5175cf51c446e02aed6b4413d2bfadd976047be0dd9d4d9425bdc58760998a70":
            raise PermissionError("original Judge replay differs")
        rows=replay.sample(4,271828)
        if not replay.admits(rows):raise PermissionError("unadmitted replay rows")
        def teacher_cache():
            teacher=load_certified_actor(ROLE,**args,update_mode="frozen")
            actor.reference=teacher.model;actor.reference_device=torch.device("cuda:0")
            # Retain exact original BF16 teacher semantics. The student profile
            # is applied only after teacher logits are committed to CPU.
            if not actor.autocast_bf16:raise PermissionError("teacher autocast differs")
            size=actor.cache_reference_rows(rows)
            del teacher;gc.collect();torch.cuda.empty_cache()
            return dict(manifest_ref=replay.manifest_ref,cache_bytes=size,row_refs=[digest(r) for r in rows],
                        input_tokens=[len(r["input_ids"]) for r in rows],assistant_tokens=[len(r["input_ids"])-r["assistant_start"] for r in rows])
        teacher=run("teacher_cache",teacher_cache)
        def joint():
            return qualify_joint_backward(actor,records,replay,rows,progress=lambda *_:fence())
        result=run("joint_backward",joint)
        longest=max(x["tokens"] for x in samples["samples"])
        stage("judge_complete");fence()
        terminal={"schema":"anvil.judge-fp32-probe.v1","pod_id":os.environ["RUNPOD_POD_ID"],
                "gpu_name":prop.name,"vram_bytes":prop.total_memory,"compute_capability":[prop.major,prop.minor],
                "torch":torch.__version__,"cuda":torch.version.cuda,"global_mount_verified":True,
                "manifest_ref":MANIFEST_REF,"registry_ref":REGISTRY_REF,"role":ROLE,"model_id":spec.model_id,
                "revision":spec.revision,"adapter_sha256":spec.adapter.sha256,"policy_ref":identity,"profile_ref":PROFILE_REF,
                "staged_bytes":copied,"staged_files":len(files),"source_hashes_verified":True,"local_index_verified":True,
                "parameter_count":parameter_count,"longest_natural_tokens":longest,"long_trajectory_covered":longest>=64,
                "joint_backward_passed":result["qualified"],"production_qualified":False,
                "optimizer_steps":0,"persistent_model_writes":False}
        print("ANVIL_GPU_STARTUP_RESULT="+json.dumps(terminal,sort_keys=True,allow_nan=False),flush=True)


def serve_probe():
    # The baked Gateway, TLS server, setup executor and one-use action fence
    # are reused unchanged. Only the qualify operation is replaced; there is
    # no path from this gateway to the sequential trainer.
    sys.path.insert(0,str(SOURCE / "scripts"))
    import anvil_live_pod_gateway as g
    sys.path.insert(0,str(SOURCE/"src"))
    from hephaestus.llm.anvil_judge_fp32_receipts import collect_fp32
    root = Path("/tmp/anvil-private-gateway")
    deadline = datetime.fromisoformat(os.environ["ANVIL_DEADLINE_UTC"])
    g.ACTIONS = ("setup", "qualify")
    original = g.command_executor(root,deadline,os.environ["ANVIL_SOURCE_SHA256"],
        os.environ["ANVIL_PACKAGE_LOCK_SHA256"],os.environ["ANVIL_SETUP_PAYLOAD_SHA256"])
    def execute(name, raw):
        if name == "setup":
            return original(name, raw)
        if name != "qualify" or raw != b"{}":
            raise PermissionError("only fixed Judge likelihood probe admitted")
        remaining = (deadline-now()).total_seconds()
        if remaining <= 1: raise TimeoutError("probe deadline")
        excluded = {"ANVIL_LIVE_TOKEN","ANVIL_TLS_KEY_B64","ANVIL_TLS_CERT_B64","RUNPOD_API_KEY",
            "RUNPOD_S3_ACCESS_KEY_ID","RUNPOD_S3_SECRET_ACCESS_KEY","HF_TOKEN","GITHUB_TOKEN","ANVIL_POSTGRES_DSN",
            "PYTHONHOME","PYTHONUSERBASE","PYTHONPLATLIBDIR"}
        env = {k:v for k,v in os.environ.items() if k not in excluded}
        env.update(PYTHONPATH=os.pathsep.join(map(str,(SOURCE/"scripts",SOURCE/"src",IMAGE_ROOT/"overlay"))),
            PYTHONNOUSERSITE="1",PYTHONDONTWRITEBYTECODE="1",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
        args = [sys.executable,"-u",str(Path(__file__).resolve()),"--probe"]
        try:
            completed = subprocess.run(args,cwd=SOURCE,env=env,capture_output=True,timeout=remaining-1,check=False)
        except subprocess.TimeoutExpired as e:
            # Timeout may cut a line midway. Retain only complete newline-terminated receipts.
            raw_stdout=e.stdout or b""
            complete=raw_stdout[:raw_stdout.rfind(b"\n")+1]
            return {"schema":"anvil.judge-fp32-envelope.v1","status":"timeout",
                    "phase_receipts":collect_fp32(complete.decode("utf-8")),
                    "result":None}
        stdout=completed.stdout.decode("utf-8")
        receipts=collect_fp32(stdout)
        if completed.returncode:
            failure=g.command_failure("cuda_qualification",completed)
            return {"schema":"anvil.judge-fp32-envelope.v1","status":"worker_failed",
                    "phase_receipts":receipts,"result":None,"failure":failure.detail}
        rows = [json.loads(l.removeprefix("ANVIL_GPU_STARTUP_RESULT=")) for l in completed.stdout.decode().splitlines() if l.startswith("ANVIL_GPU_STARTUP_RESULT=")]
        if len(rows) != 1: raise RuntimeError("missing unique GPU startup result")
        return {"schema":"anvil.judge-fp32-envelope.v1","status":"completed",
                "phase_receipts":receipts,"result":rows[0]}
    worker = g.Gateway(root,os.environ["ANVIL_LIVE_TOKEN"],deadline,execute)
    fd=os.open(root/"telemetry.jsonl",os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600);os.close(fd)
    os.environ["ANVIL_TELEMETRY_PATH"]=str(root/"telemetry.jsonl")
    g.telemetry_emit("stage",stage="gateway_ready")
    g.Thread(target=g.sample_telemetry,args=(deadline,),daemon=True).start()
    g.serve(worker)

if __name__ == "__main__":
    if sys.argv[1:] == ["--probe"]:
        try: probe()
        except Exception as error:
            sys.path.insert(0,str(SOURCE/"scripts"))
            from anvil_live_pod_gateway import report_worker_error
            # Existing controller admits only basename/line/function frames,
            # never exception messages, source snippets or absolute paths.
            for f in traceback.extract_tb(error.__traceback__)[-12:]:
                name=Path(f.filename).name
                if (re.fullmatch(r"[A-Za-z0-9_]{1,80}\.py",name)
                    and re.fullmatch(r"[A-Za-z0-9_<>]{1,80}",f.name)
                    and 0<f.lineno<10_000_000):
                    print(f"ANVIL_WORKER_FRAME={name}:{f.lineno}:{f.name}",file=sys.stderr,flush=True)
            report_worker_error(error)
            raise SystemExit(1) from None
    elif not sys.argv[1:]:
        serve_probe()
    else:
        raise SystemExit("invalid startup probe mode")
