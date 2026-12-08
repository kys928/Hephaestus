"""Disposable GPU-only startup probe; never invokes the Anvil training worker."""
import json, os, sys, subprocess, re, traceback
from datetime import datetime, timezone
from pathlib import Path
from hashlib import sha256
from shutil import disk_usage
from tempfile import TemporaryDirectory
from concurrent.futures import ThreadPoolExecutor

IMAGE_ROOT = Path("/opt/anvil-runtime")
SOURCE = IMAGE_ROOT / "source"
ROLE = "diagnosis"
REGISTRY_REF = "sha256:b48e3bb7cdc7f397cbdfb99384786c0d4b9c81e5ef0d404df6575f5a34a01b7d"
MANIFEST_REF = "sha256:8733d63099a9922863416cf50ad612cc3c3fcafd63404dc8c931f4cf92a63885"
SKU = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
GLOBAL = "cmw51pjsk000007l9a0mv1jga"
ROLE_BYTES = 7732479670
ROLE_FILES = 12

def now():
    return datetime.now(timezone.utc)

def emit_probe_stage(telemetry_emit, name):
    # The historical baked telemetry schema has no "global_mount" stage.
    # Preserve the diagnostic label on stdout, but use the existing readback
    # vocabulary on the authenticated telemetry stream.
    label = "acquired_cache_readback" if name == "global_mount" else name
    print("ANVIL_WORKER_STAGE=" + name, flush=True)
    telemetry_emit("stage", rank=0, stage=label)

def probe():
    sys.path[:0] = [str(SOURCE / "scripts"), str(SOURCE / "src"), str(IMAGE_ROOT / "overlay")]
    import torch
    from hephaestus.schemas.anvil_ctde import digest
    from hephaestus.providers.runpod.global_volume import GlobalVolumeConfig, global_role_archive_source
    from hephaestus.production.original_cuda_identity import verified_original_roles
    from hephaestus.production.anvil_ctde import load_certified_actor
    from anvil_ctde_active_cache import historical_acquisition
    from anvil_ctde_sequential_stage import PRIORITY_DIR
    from anvil_stage_priority_models import open_regular, validate_offline_index
    from anvil_ctde_sequential_models import checkpoint_budget
    from anvil_live_pod_gateway import telemetry_emit
    def stage(name):
        emit_probe_stage(telemetry_emit, name)
    deadline = datetime.fromisoformat(os.environ["ANVIL_SETUP_DEADLINE_UTC"])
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
    stack, _ = verified_original_roles(REGISTRY_REF)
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
    required = checkpoint_budget(manifest, 1) + 57_704_195_176
    with TemporaryDirectory(prefix="anvil-gpu-startup-", dir="/tmp") as work:
        root = Path(work)
        free = disk_usage(root).free
        if root.resolve() != root or root.is_relative_to(volume.mount_path) or free < ROLE_BYTES + 1_000_000_000:
            raise PermissionError("private scratch unavailable")
        cache = root / "base-cache"
        relative = Path("models--" + spec.model_id.replace("/", "--")) / "snapshots" / spec.revision
        src = volume.mount_path / PRIORITY_DIR / relative
        dst = cache / relative
        if src.resolve(strict=True) != src:
            raise PermissionError("noncanonical source snapshot")
        dst.mkdir(parents=True, mode=0o700)
        stage("model_staging")
        def copy(item):
            name, info = item
            if Path(name).name != name or name.startswith("."):
                raise PermissionError("unexpected model member")
            count = info["bytes"]; remaining = count; h = sha256()
            with open_regular(src / name, count) as stream, (dst / name).open("xb") as target:
                while remaining:
                    fence()
                    block = stream.read(min(remaining, 8 << 20))
                    if not block: raise ValueError("truncated source")
                    h.update(block); target.write(block); remaining -= len(block)
                if h.hexdigest() != info["sha256"]: raise ValueError("model digest differs")
            if (dst / name).stat().st_size != count: raise ValueError("local model length differs")
            (dst / name).chmod(0o400)
            return count
        cores = len(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else (os.cpu_count() or 1)
        with ThreadPoolExecutor(max_workers=max(1,min(8,cores-2))) as pool:
            copied = sum(pool.map(copy, sorted(files.items(), key=lambda item:-item[1]["bytes"])))
        fence(); stage("model_manifest")
        if copied != ROLE_BYTES: raise ValueError("staging incomplete")
        validate_offline_index(dst, files)
        stage("diagnosis_load"); fence()
        torch.cuda.reset_peak_memory_stats(0)
        actor = load_certified_actor(ROLE, registry_ref=REGISTRY_REF,
            adapter_source=global_role_archive_source(volume, stack), bucket=GLOBAL,
            adapter_cache=root / "adapters", hf_cache=cache, device="cuda:0",
            update_mode="full", reference_device=None)
        actor.model.requires_grad_(False)
        actor.model.eval()
        params = list(actor.model.parameters())
        if not params or any(p.device.type != "cuda" or p.device.index != 0 or p.requires_grad for p in params):
            raise RuntimeError("loaded model not fully frozen on the selected CUDA device")
        parameter_count = sum(p.numel() for p in params)
        torch.cuda.synchronize(0); fence()
        peak = torch.cuda.max_memory_allocated(0)
        if peak <= 0 or parameter_count <= 0:
            raise RuntimeError("missing real CUDA allocation")
        result = {"schema":"anvil.gpu-startup-probe.v1","pod_id":os.environ["RUNPOD_POD_ID"],
            "gpu_name":prop.name,"vram_bytes":prop.total_memory,"compute_capability":[prop.major,prop.minor],
            "torch":torch.__version__,"cuda":torch.version.cuda,"bf16_cuda_probe":True,
            "global_mount_verified":True,"manifest_ref":MANIFEST_REF,"registry_ref":REGISTRY_REF,
            "role":ROLE,"model_id":spec.model_id,"revision":spec.revision,"adapter_sha256":spec.adapter.sha256,
            "staged_bytes":copied,"staged_files":len(files),"source_hashes_verified":True,"local_index_verified":True,
            "model_loaded":True,"parameter_count":parameter_count,"peak_cuda_bytes":peak,
            "host_ram_bytes":host,"full_training_host_ram_gate":host >= 128*1024**3,
            "scratch_free_bytes":free,"full_training_scratch_required_bytes":required,
            "full_training_scratch_gate":free >= required,"optimizer_steps":0,"training":False,
            "persistent_model_writes":False}
        stage("diagnosis_complete")
        print("ANVIL_GPU_STARTUP_RESULT="+json.dumps(result,sort_keys=True),flush=True)

def serve_probe():
    # The baked Gateway, TLS server, setup executor and one-use action fence
    # are reused unchanged. Only the qualify operation is replaced; there is
    # no path from this gateway to the sequential trainer.
    sys.path.insert(0,str(SOURCE / "scripts"))
    import anvil_live_pod_gateway as g
    root = Path("/tmp/anvil-private-gateway")
    deadline = datetime.fromisoformat(os.environ["ANVIL_DEADLINE_UTC"])
    g.ACTIONS = ("setup", "qualify")
    original = g.command_executor(root,deadline,os.environ["ANVIL_SOURCE_SHA256"],
        os.environ["ANVIL_PACKAGE_LOCK_SHA256"],os.environ["ANVIL_SETUP_PAYLOAD_SHA256"])
    def execute(name, raw):
        if name == "setup":
            return original(name, raw)
        if name != "qualify" or raw != b"{}":
            raise PermissionError("only fixed startup probe admitted")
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
            failure = g.command_failure("cuda_qualification",subprocess.CompletedProcess(args,1,e.stdout or b"",e.stderr or b""))
            raise g.WorkerStepFailure("cuda_qualification","timeout",**{k:v for k,v in failure.detail.items() if k in ("operation_stage","stdout_bytes","stderr_bytes")}) from None
        if completed.returncode: raise g.command_failure("cuda_qualification",completed)
        rows = [json.loads(l.removeprefix("ANVIL_GPU_STARTUP_RESULT=")) for l in completed.stdout.decode().splitlines() if l.startswith("ANVIL_GPU_STARTUP_RESULT=")]
        if len(rows) != 1: raise RuntimeError("missing unique GPU startup result")
        return rows[0]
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
