"""Private, authenticated, one-shot GPU transport bootstrap (stdlib only).

The controller supplies a digest-pinned source archive and hashed dependency
lock. No control-plane credentials, shell command endpoint or model downloads.
"""
from datetime import datetime, timezone
from base64 import b64decode
import ssl
from hashlib import sha256
from hmac import compare_digest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import os
from pathlib import Path, PurePosixPath
import re
from shutil import disk_usage
import subprocess
import sys
import tarfile
import zipfile
from threading import Lock, Thread

ACTIONS = ("setup", "qualify", "slot-0", "slot-1", "slot-2", "slot-3")
MAX_SOURCE = 16 * 1024 * 1024
MAX_SETUP = 128 * 1024 * 1024
MAX_WHEEL = 64 * 1024 * 1024
MAX_CAPSULE = 2 * 1024 * 1024
MAX_EXTRACTED = 64 * 1024 * 1024
MAX_OVERLAY_EXPANDED = 512 * 1024 * 1024


def extract_source(raw, destination, expected_hash):
    if len(raw) > MAX_SOURCE or sha256(raw).hexdigest() != expected_hash:
        raise ValueError("source archive differs from pinned bytes")
    destination.mkdir(mode=0o700, exist_ok=False)
    total = 0
    seen = set()
    with tarfile.open(fileobj=BytesIO(raw), mode="r:gz") as archive:
        for member in archive:
            path = PurePosixPath(member.name)
            if (path.is_absolute() or ".." in path.parts or not path.parts
                    or member.name in seen or "\\" in member.name):
                raise ValueError("unsafe or duplicate source member")
            seen.add(member.name)
            if not (member.isdir() or member.isfile()):
                raise ValueError("links or special archive objects forbidden")
            if member.isfile():
                total += member.size
                if total > MAX_EXTRACTED:
                    raise ValueError("source expanded beyond ceiling")
            target = destination.joinpath(*path.parts)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                stream = archive.extractfile(member)
                with target.open("xb") as output:
                    output.write(stream.read(member.size + 1))
                if target.stat().st_size != member.size:
                    raise ValueError("archive member length differs")


def wheel_hashes(lock):
    hashes=set()
    for line in lock.decode("ascii").splitlines():
        match=re.fullmatch(r"[a-z0-9-]+==[^ ]+ --hash=sha256:([a-f0-9]{64})",line)
        if not match or match[1] in hashes:
            raise ValueError("invalid or duplicate wheel lock")
        hashes.add(match[1])
    if not hashes:
        raise ValueError("empty wheel lock")
    return hashes


def check_wheel(name,raw,remaining):
    if (not re.fullmatch(r"[A-Za-z0-9_.+!-]+\.whl",name)
            or not 0<len(raw)<=MAX_WHEEL):
        raise ValueError("invalid wheel name or size")
    digest=sha256(raw).hexdigest()
    if digest not in remaining:
        raise ValueError("wheel bytes differ from dependency lock")
    remaining.remove(digest)


def make_setup_payload(source, wheelhouse, lock):
    """Controller-side packaging; all bytes must match the reviewed lock."""
    if not 0<len(source)<=MAX_SOURCE:
        raise ValueError("source archive exceeds bound")
    remaining=wheel_hashes(lock)
    blob=BytesIO()
    with zipfile.ZipFile(blob,"w",compression=zipfile.ZIP_STORED) as out:
        out.writestr("source.tar.gz",source)
        for path in sorted(wheelhouse.iterdir()):
            if path.is_symlink() or not path.is_file() or path.stat().st_size>MAX_WHEEL:
                raise ValueError("unexpected wheelhouse entry")
            raw=path.read_bytes()
            check_wheel(path.name,raw,remaining)
            out.writestr("wheels/"+path.name,raw)
            if blob.tell()>MAX_SETUP:
                raise ValueError("setup payload exceeds bound")
    if remaining or blob.tell()>MAX_SETUP:
        raise ValueError("incomplete or oversized wheelhouse")
    return blob.getvalue()


def extract_setup_payload(raw,root,source_hash,lock_hash,payload_hash):
    """No network, no links, no unchecked package bytes or arbitrary extraction."""
    if not 0<len(raw)<=MAX_SETUP or sha256(raw).hexdigest()!=payload_hash:
        raise ValueError("setup payload differs from pinned bytes")
    source=root/"source"
    wheelhouse=root/"wheels"
    with zipfile.ZipFile(BytesIO(raw)) as z:
        entries=z.infolist()
        names=[i.filename for i in entries]
        if (len(names)!=len(set(names)) or "source.tar.gz" not in names
                or len(names)>128 or sum(i.file_size for i in entries)>MAX_SETUP
                or any(i.compress_type!=zipfile.ZIP_STORED for i in entries)):
            raise ValueError("invalid setup archive")
        source_entry=z.getinfo("source.tar.gz")
        if not 0<source_entry.file_size<=MAX_SOURCE:
            raise ValueError("invalid source size")
        extract_source(z.read(source_entry),source,source_hash)
        lock=source/"requirements-anvil-live.lock"
        if not lock.is_file() or sha256(lock.read_bytes()).hexdigest()!=lock_hash:
            raise ValueError("dependency lock differs")
        remaining=wheel_hashes(lock.read_bytes())
        wheelhouse.mkdir(mode=0o700,exist_ok=False)
        for info in entries:
            if info.filename=="source.tar.gz":
                continue
            if (not info.filename.startswith("wheels/") or
                    not 0<info.file_size<=MAX_WHEEL):
                raise ValueError("unexpected setup archive entry")
            name=info.filename.removeprefix("wheels/")
            if not re.fullmatch(r"[A-Za-z0-9_.+!-]+\.whl",name):
                raise ValueError("invalid wheel filename")
            data=z.read(info)
            check_wheel(name,data,remaining)
            with (wheelhouse/name).open("xb") as f:
                f.write(data)
        if remaining:
            raise ValueError("missing locked wheels")
    return source,wheelhouse


def make_prebuilt_payload(source,overlay):
    """Package the CPU-prepared dependency overlay with the exact source."""
    if not 0<len(source)<=MAX_SOURCE or not 0<len(overlay)<=MAX_SETUP:
        raise ValueError("invalid source or overlay size")
    blob=BytesIO()
    with zipfile.ZipFile(blob,"w",compression=zipfile.ZIP_STORED) as out:
        out.writestr("source.tar.gz",source)
        out.writestr("overlay.tar.gz",overlay)
    if blob.tell()>MAX_SETUP:
        raise ValueError("prebuilt payload exceeds bound")
    return blob.getvalue()


def extract_overlay(raw,destination):
    """Extract only ordinary package files from the digest-bound CPU build."""
    destination.mkdir(mode=0o700,exist_ok=False)
    seen=set()
    total=0
    with tarfile.open(fileobj=BytesIO(raw),mode="r:gz") as archive:
        for member in archive:
            path=PurePosixPath(member.name)
            if (not path.parts or path.is_absolute() or ".." in path.parts
                    or "\\" in member.name or member.name in seen
                    or not (member.isdir() or member.isfile())):
                raise ValueError("unsafe overlay member")
            seen.add(member.name)
            if len(seen)>100000:
                raise ValueError("too many overlay files")
            target=destination.joinpath(*path.parts)
            if member.isdir():
                target.mkdir(parents=True,exist_ok=True)
                continue
            total+=member.size
            if total>MAX_OVERLAY_EXPANDED or member.size>MAX_OVERLAY_EXPANDED:
                raise ValueError("expanded overlay exceeds bound")
            target.parent.mkdir(parents=True,exist_ok=True)
            with target.open("xb") as out:
                data=archive.extractfile(member)
                remaining=member.size
                while remaining:
                    chunk=data.read(min(1024*1024,remaining))
                    if not chunk:
                        raise ValueError("truncated overlay file")
                    out.write(chunk)
                    remaining-=len(chunk)
    if not any(destination.glob("*.dist-info")):
        raise ValueError("overlay has no distribution metadata")


def extract_prebuilt_payload(raw,root,source_hash,lock_hash,payload_hash):
    if not 0<len(raw)<=MAX_SETUP or sha256(raw).hexdigest()!=payload_hash:
        raise ValueError("setup payload differs from pinned bytes")
    source=root/"source"
    overlay=root/"overlay"
    with zipfile.ZipFile(BytesIO(raw)) as z:
        entries=z.infolist()
        if (len(entries)!=2 or {i.filename for i in entries}!={"source.tar.gz","overlay.tar.gz"}
                or any(i.compress_type!=zipfile.ZIP_STORED for i in entries)
                or sum(i.file_size for i in entries)>MAX_SETUP):
            raise ValueError("invalid prebuilt payload")
        info=z.getinfo("source.tar.gz")
        if not 0<info.file_size<=MAX_SOURCE:
            raise ValueError("invalid source size")
        extract_source(z.read(info),source,source_hash)
        lock=source/"requirements-anvil-live.lock"
        if not lock.is_file() or sha256(lock.read_bytes()).hexdigest()!=lock_hash:
            raise ValueError("dependency lock differs")
        extract_overlay(z.read("overlay.tar.gz"),overlay)
    return source,overlay


class WorkerStepFailure(RuntimeError):
    def __init__(self, step, reason, returncode=None, **observations):
        super().__init__(step)
        self.detail = {"step": step, "reason": reason, "returncode": returncode, **observations}


def diagnostic_reason(raw, default):
    data = raw.lower()
    categories=[
        ("externally_managed_environment",(b"externally-managed-environment",)),
        ("cuda_out_of_memory", (b"cuda out of memory", b"outofmemoryerror")),
        ("nccl_collective_timeout",(b"watchdog caught collective operation timeout",b"nccl operation timeout",b"collective operation timeout")),
        ("cache_preflight_timeout",(b"cache preflight wait deadline reached",)),
        ("worker_signal_exit",(b"signal 6 (sigabrt)",b"signal 9 (sigkill)",b"signal 15 (sigterm)")),
        ("cuda_runtime", (b"cuda error", b"cuda driver", b"failed exact cuda", b"bf16 cuda smoke")),
        ("generation_timeout", (b"hard generation window",)),
        ("native_library", (b"undefined symbol", b"cannot open shared object file")),
        ("import_failure",(b"modulenotfounderror",b"importerror")),
        ("effective_environment_mismatch", (b"effective locked distribution differs",
          b"imported cryptography differs", b"pinned cuda torch differs", b"runtime overlay import origin")),
        ("disk_exhausted",(b"no space left on device",)),
        ("dependency_hash_mismatch",(b"do not match the hashes",b"hash mismatch")),
        ("model_integrity", (b"model payload differs", b"tensor mapping differs", b"byte length differs")),
        ("global_mount", (b"global volume mount absent", b"global mount absent", b"offline cache differs")),
        ("dependency_unavailable",(b"no matching distribution found",b"could not find a version")),
        ("network_or_dns",(b"temporary failure in name resolution",b"connection refused",b"network is unreachable",b"read timed out",b"connection broken")),
        ("tls_certificate",(b"certificate_verify_failed",b"certificate verify failed")),
        ("package_conflict",(b"has requirement",b"not installed",b"incompatible")),
        ("replay_manifest_mismatch",(b"role replay differs",)),
        ("replay_token_boundary",(b"original role replay token boundary differs",)),
        ("likelihood_replay_mismatch",(b"masked likelihood replay differs",b"rollout and differentiable masked likelihood disagree")),
        ("grammar_mask_mismatch",(b"sampled token outside grammar",b"retained token violates mask",b"token after completed grammar")),
        ("actor_prompt_invalid",(b"actor prompt exceeds bound",b"one actor prompt required",b"no room for completion")),
        ("permission_denied",(b"permission denied",)),
    ]
    return next((label for label, needles in categories if any(n in data for n in needles)), default)


def report_worker_error(error):
    # Only a type and fixed diagnosis can leave a disposable worker process.
    reason = diagnostic_reason(str(error).encode("utf-8", errors="replace"), "nonzero_exit")
    print(f"ANVIL_WORKER_EXCEPTION={type(error).__name__}:{reason}", file=sys.stderr, flush=True)


def command_failure(step, result):
    # Preserve bounded diagnostics without returning raw subprocess output.
    observations = {"stdout_bytes": len(result.stdout), "stderr_bytes": len(result.stderr)}
    stages = re.findall(rb"^ANVIL_WORKER_STAGE=([a-z_]{1,40})\r?$", result.stdout, re.MULTILINE)
    if stages:
        observations["operation_stage"] = stages[-1].decode("ascii")
    errors = re.findall(
        rb"^ANVIL_WORKER_EXCEPTION=([A-Za-z]{1,40}):([a-z_]{1,40})\r?$", result.stderr, re.MULTILINE
    )
    if errors:
        exception_type, reason = errors[-1]
        observations["exception_type"] = exception_type.decode("ascii")
        reason = reason.decode("ascii")
    else:
        reason = diagnostic_reason(result.stderr, "nonzero_exit")
    frames=re.findall(rb"^ANVIL_WORKER_FRAME=([A-Za-z0-9_]{1,80}\.py:[0-9]{1,7}:[A-Za-z0-9_<>]{1,80})\r?$",result.stderr,re.MULTILINE)
    if frames:observations["worker_frames"]=[f.decode("ascii") for f in frames[-12:]]
    mismatch=re.findall(rb"^ANVIL_REPLAY_MISMATCH=(judge|diagnosis|planner|controller|evaluator):(sha256:[0-9a-f]{64}):(sha256:[0-9a-f]{64})\r?$",result.stderr,re.MULTILINE)
    if mismatch:
        role,expected,actual=(v.decode("ascii") for v in mismatch[-1])
        observations["replay_mismatch"]={"role":role,"expected":expected,"actual":actual}
    # Retain only validated numeric observations for the known likelihood gate.
    for raw in re.findall(rb"^ANVIL_LIKELIHOOD_MISMATCH=(\{[^\r\n]{1,512}\})\r?$",result.stderr,re.MULTILINE):
        try:
            row=json.loads(raw)
            import math
            if (set(row)=={"role","tokens","error","tolerance"} and row["role"] in ("diagnosis","planner")
                and type(row["tokens"]) is int and 1<=row["tokens"]<=384
                and type(row["tolerance"]) in (int,float) and row["tolerance"]==max(.1,.002*row["tokens"])
                and (row["error"] is None or (type(row["error"]) in (int,float) and math.isfinite(row["error"]) and row["error"]>row["tolerance"]))):
                observations["likelihood_mismatch"]=row
        except (ValueError,TypeError,KeyError):pass
    return WorkerStepFailure(step, reason, result.returncode, **observations)


def filesystem_observation(root):
    try:
        return {"worker_free_disk_bytes": disk_usage(root).free}
    except OSError:
        return {}


class Gateway:
    def __init__(self, root, token, deadline, executor):
        if not re.fullmatch(r"[a-f0-9]{64}", token) or deadline.tzinfo is None:
            raise ValueError("exact private session token and absolute deadline required")
        self.root, self.token, self.deadline, self.executor = root, token, deadline, executor
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.lock = Lock()

    def authorized(self, value):
        return compare_digest(value or "", "Bearer " + self.token)

    def status(self, name):
        if name not in ACTIONS:
            raise ValueError("unknown operation")
        terminal = self.root / (name + ".result.json")
        if terminal.exists():
            return json.loads(terminal.read_bytes())
        return {"status": "running" if (self.root / (name + ".consumed")).exists() else "not_started"}

    def start(self, name, raw):
        if name not in ACTIONS or datetime.now(timezone.utc) >= self.deadline:
            raise PermissionError("operation outside bounded mission")
        limit = MAX_SETUP if name == "setup" else MAX_CAPSULE
        if len(raw) > limit:
            raise ValueError("operation exceeds payload ceiling")
        if name == "qualify" and raw != b"{}":
            raise ValueError("qualify does not accept a command")
        if name.startswith("slot-"):
            capsule = json.loads(raw)
            if capsule.get("slot") != int(name[-1]) or capsule.get("schema") != "anvil.worker-capsule.v1":
                raise ValueError("capsule differs from exact slot")
        with self.lock:
            if self.status(name)["status"] != "not_started":
                return False
            if any(self.status(previous)["status"] != "complete" for previous in ACTIONS[:ACTIONS.index(name)]):
                raise PermissionError("predecessor operation is incomplete")
            # Consume before launching; a crash or lost HTTP acknowledgement
            # cannot turn into another inference.
            with (self.root / (name + ".consumed")).open("xb") as marker:
                marker.write(sha256(raw).hexdigest().encode())
                marker.flush()
                os.fsync(marker.fileno())
            Thread(target=self._run, args=(name, raw), daemon=True).start()
            return True

    def _run(self, name, raw):
        try:
            result = {"status": "complete", "result": self.executor(name, raw)}
        except Exception as exc:
            result = {"status": "failed", "error_type": type(exc).__name__}
            if isinstance(exc, WorkerStepFailure):
                result["detail"] = dict(exc.detail, **filesystem_observation(self.root))
        encoded = json.dumps(result, sort_keys=True, allow_nan=False).encode()
        if len(encoded) > MAX_CAPSULE:
            encoded = b'{"status":"failed","error_type":"ResultTooLarge"}'
        tmp = self.root / (name + ".result.tmp")
        with tmp.open("xb") as output:
            output.write(encoded)
            output.flush()
            os.fsync(output.fileno())
        os.replace(tmp, self.root / (name + ".result.json"))


def command_executor(root, deadline, source_hash, lock_hash, payload_hash):
    source = root / "source"
    mode=os.environ.get("ANVIL_CTDE_QUALIFICATION")
    ctde=mode in ("distributed-runtime-v1","sequential-runtime-v1")

    def run(args, raw=None, runtime_ref=None, maximum_seconds=600, *, step):
        remaining = (deadline - datetime.now(timezone.utc)).total_seconds()
        if remaining <= 0:
            raise TimeoutError("execution deadline reached")
        env = {k: v for k, v in os.environ.items() if k not in {
            "ANVIL_LIVE_TOKEN", "ANVIL_TLS_KEY_B64", "ANVIL_TLS_CERT_B64", "RUNPOD_API_KEY", "ANVIL_POSTGRES_DSN",
            "RUNPOD_S3_ACCESS_KEY_ID", "RUNPOD_S3_SECRET_ACCESS_KEY", "HF_TOKEN", "GITHUB_TOKEN",
            "PYTHONHOME", "PYTHONUSERBASE", "PYTHONPLATLIBDIR",
        }}
        env.update(PYTHONPATH=os.pathsep.join((str(source/"src"),str(root/"overlay"))),
                   PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
                   HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        if runtime_ref is not None:
            env["ANVIL_RUNTIME_REF"] = runtime_ref
        try:
            result = subprocess.run(args, cwd=source, env=env, input=raw, capture_output=True,
                                    timeout=min(remaining, maximum_seconds), check=False)
        except subprocess.TimeoutExpired as error:
            detail = command_failure(step, subprocess.CompletedProcess(
                args, 0, error.stdout or b"", error.stderr or b""
            )).detail
            raise WorkerStepFailure(step, "timeout", exception_type=type(error).__name__,
                                    **{key: detail[key] for key in
                                       ("operation_stage", "stdout_bytes", "stderr_bytes") if key in detail}) from None
        except OSError as error:
            raise WorkerStepFailure(step, "process_start_failed", exception_type=type(error).__name__) from None
        if result.returncode:
            raise command_failure(step,result)
        if len(result.stdout)>MAX_CAPSULE:
            raise WorkerStepFailure(step,"output_ceiling")
        return result.stdout.decode("utf-8")

    def execute(name, raw):
        if name == "setup":
            try:
                extract_prebuilt_payload(raw,root,source_hash,lock_hash,payload_hash)
            except OSError as error:
                reason = diagnostic_reason(str(error).encode(), "filesystem_failure")
                raise WorkerStepFailure("source_extract", reason, exception_type=type(error).__name__) from None
            except (ValueError, tarfile.TarError, zipfile.BadZipFile) as error:
                raise WorkerStepFailure("source_extract", "archive_rejected",
                                        exception_type=type(error).__name__) from None
            # No package manager, network access, or global site mutation on GPU.
            if ctde:
                run([sys.executable,"-u","scripts/anvil_ctde_effective_environment.py",str(root/"overlay")],step="environment_imports")
                return {"source_sha256":source_hash,"lock_sha256":lock_hash,"setup_payload_sha256":payload_hash}
            output=root/"effective.json"
            run([sys.executable,"-u","scripts/anvil_effective_environment.py",
                 str(source/"requirements-anvil-live.lock"),str(output),str(root/"overlay")],step="environment_imports")
            expected=source/"configs/research/anvil_runtime_image_qualification.json"
            if json.loads(output.read_bytes())!=json.loads(expected.read_bytes()):
                raise WorkerStepFailure("environment_imports","effective_environment_mismatch")
            return {"source_sha256":source_hash,"lock_sha256":lock_hash,"setup_payload_sha256":payload_hash}
        if name == "qualify":
            if mode=="sequential-runtime-v1":
                from base64 import b64decode
                plan_raw=b64decode(os.environ["ANVIL_SEQUENTIAL_PLAN_B64"],validate=True)
                if len(plan_raw)>32768 or sha256(plan_raw).hexdigest()!=os.environ["ANVIL_SEQUENTIAL_PLAN_SHA256"]:
                    raise PermissionError("frozen worker plan differs")
                plan=json.loads(plan_raw)
                plan.update(pod_id=os.environ["RUNPOD_POD_ID"],deadline=deadline.isoformat())
                encoded=json.dumps(plan,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()
                path=root/"sequential-plan.json"
                with path.open("xb") as f:f.write(encoded)
                work=root/"sequential-work"
                work.mkdir(mode=0o700,exist_ok=False)
                out=run([sys.executable,"-u","scripts/anvil_ctde_sequential_worker.py","--plan",str(path),
                         "--expected-plan-ref","sha256:"+sha256(encoded).hexdigest(),"--root",str(work)],
                        maximum_seconds=6600,step="cuda_qualification")
                rows=[json.loads(line.removeprefix("CTDE_SEQUENTIAL_REAL_RESULT=")) for line in out.splitlines()
                      if line.startswith("CTDE_SEQUENTIAL_REAL_RESULT=")]
                if len(rows)!=1:raise RuntimeError("missing unique sequential result")
                return rows[0]
            if ctde:
                try:
                    out=run([sys.executable,"-u","-m","torch.distributed.run","--nnodes=1","--node-rank=0","--rdzv-backend=static",
                        "--master-addr=127.0.0.1","--master-port=29500","--nproc-per-node=2","--max-restarts=0",
                        "scripts/anvil_ctde_gpu_worker.py"],maximum_seconds=2700,step="cuda_qualification")
                except WorkerStepFailure as exc:
                    evidence_root=Path("/tmp/ctde-gpu-qualification")
                    progress=evidence_root/"progress.json"
                    retained=json.loads(progress.read_bytes()) if progress.is_file() and progress.stat().st_size<=MAX_CAPSULE else {"roles":[]}
                    evidence={}
                    for key in ("cache-progress","cache-preflight","startup-evidence","diagnosis-sampling","planner-sampling"):
                        path=evidence_root/(key+".json")
                        if path.is_file() and not path.is_symlink() and path.stat().st_size<=8192:
                            try:
                                doc=json.loads(path.read_bytes())
                                if isinstance(doc,dict):evidence[key]=doc
                            except (OSError,ValueError):pass
                    return {"schema":"anvil.ctde-real-gpu-incomplete.v1","pod_id":os.environ["RUNPOD_POD_ID"],
                            "roles":retained["roles"],"failure":exc.detail,"partial_evidence":evidence,
                            "scientific_collective_learning":False,"production_promotion_authorized":False}
                rows=[json.loads(line.removeprefix("CTDE_REAL_GPU_RESULT=")) for line in out.splitlines() if line.startswith("CTDE_REAL_GPU_RESULT=")]
                if len(rows)!=1:raise RuntimeError("missing unique distributed real GPU result")
                return rows[0]
            out = run([sys.executable, "-u", "scripts/anvil_qualify_cuda_offline.py"], maximum_seconds=900,step="cuda_qualification")
            rows = []
            for line in out.splitlines():
                if line.startswith("{"):
                    doc = json.loads(line)
                    if doc.get("schema") == "anvil.cuda-offline-load.v1":
                        rows.append(doc)
            if [r["role"] for r in rows] != ["diagnosis", "planner"]:
                raise RuntimeError("missing exact two-role load evidence")
            runtime = {"schema": "anvil.qualified-runtime.v1", "pod_id": os.environ["RUNPOD_POD_ID"],
                       "source_sha256": source_hash, "lock_sha256": lock_hash, "loads": rows}
            ref = "sha256:" + sha256(json.dumps(runtime, sort_keys=True, separators=(",", ":"),
                            ensure_ascii=False, allow_nan=False).encode()).hexdigest()
            return {"runtime": runtime, "runtime_ref": ref}
        qualified = json.loads((root / "qualify.result.json").read_bytes())
        if qualified.get("status") != "complete":
            raise PermissionError("runtime qualification absent")
        runtime_ref = qualified["result"]["runtime_ref"]
        if json.loads(raw).get("runtime_ref") != runtime_ref:
            raise PermissionError("slot differs from actual worker load evidence")
        out = run([sys.executable, "-u", "scripts/anvil_live_worker.py"], raw, runtime_ref=runtime_ref,step="specialist_inference")
        rows = [json.loads(line.removeprefix("ANVIL_LIVE_RECEIPT=")) for line in out.splitlines()
                if line.startswith("ANVIL_LIVE_RECEIPT=")]
        if len(rows) != 1:
            raise RuntimeError("missing unique actual worker receipt")
        return rows[0]
    return execute


def serve(gateway):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def setup(self):
            super().setup()
            self.connection.settimeout(20)

        def reply(self, code, doc):
            data = json.dumps(doc, sort_keys=True, allow_nan=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def check(self):
            if not gateway.authorized(self.headers.get("Authorization")):
                self.reply(403, {"status": "denied"})
                return False
            return True

        def do_GET(self):
            if not self.check():
                return
            if self.path == "/health":
                self.reply(200, {"status": "ready"})
            elif self.path.startswith("/result/") and self.path[8:] in ACTIONS:
                self.reply(200, gateway.status(self.path[8:]))
            else:
                self.reply(404, {"status": "unknown"})

        def do_POST(self):
            if not self.check():
                return
            name = self.path.removeprefix("/execute/")
            if self.path != "/execute/" + name or name not in ACTIONS:
                self.reply(404, {"status": "unknown"})
                return
            try:
                size = int(self.headers.get("Content-Length", "-1"))
                limit = MAX_SETUP if name == "setup" else MAX_CAPSULE
                if not 0 <= size <= limit:
                    raise ValueError("payload length")
                raw = self.rfile.read(size)
                if len(raw) != size:
                    raise ValueError("truncated request")
                started = gateway.start(name, raw)
                self.reply(202 if started else 409, {"status": "consumed"})
            except (ValueError, PermissionError):
                self.reply(400, {"status": "rejected"})

    server = ThreadingHTTPServer(("0.0.0.0", 8787), Handler)
    cert_b64=os.environ.get("ANVIL_TLS_CERT_B64")
    key_b64=os.environ.get("ANVIL_TLS_KEY_B64")
    if cert_b64 or key_b64:
        if not cert_b64 or not key_b64:
            raise PermissionError("incomplete session TLS material")
        cert_path=gateway.root/"session-cert.pem"
        key_path=gateway.root/"session-key.pem"
        for path,encoded in ((cert_path,cert_b64),(key_path,key_b64)):
            fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
            with os.fdopen(fd,"wb") as stream:
                stream.write(b64decode(encoded,validate=True))
        context=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.minimum_version=ssl.TLSVersion.TLSv1_2
        context.load_cert_chain(cert_path,key_path)
        # Set timeout before TLS handshake on each accepted connection; no stalled
        # public client can block the server's acceptance loop indefinitely.
        original_get=server.get_request
        def get_tls_request():
            conn,addr=original_get()
            conn.settimeout(3)
            try:
                return context.wrap_socket(conn,server_side=True),addr
            except Exception:
                conn.close()
                raise
        server.get_request=get_tls_request
        cert_path.unlink()
        key_path.unlink()
        print("ANVIL_GATEWAY_EVENT=tls_enabled",flush=True)
    print("ANVIL_GATEWAY_EVENT=listener_bound", flush=True)
    server.timeout = 1
    try:
        while datetime.now(timezone.utc) < gateway.deadline:
            server.handle_request()
    finally:
        server.server_close()


if __name__ == "__main__":
    print("ANVIL_GATEWAY_EVENT=bootstrap_entered", flush=True)
    try:
        root = Path("/tmp/anvil-private-gateway")
        deadline = datetime.fromisoformat(os.environ["ANVIL_DEADLINE_UTC"])
        if os.environ.get("ANVIL_CTDE_QUALIFICATION") in ("distributed-runtime-v1","sequential-runtime-v1"):
            ACTIONS=("setup","qualify")
        gateway = Gateway(root, os.environ["ANVIL_LIVE_TOKEN"], deadline,
                          command_executor(root, deadline, os.environ["ANVIL_SOURCE_SHA256"],
                                           os.environ["ANVIL_PACKAGE_LOCK_SHA256"],
                                           os.environ["ANVIL_SETUP_PAYLOAD_SHA256"]))
        print("ANVIL_GATEWAY_EVENT=env_validated", flush=True)
        serve(gateway)
    except Exception as exc:
        print("ANVIL_GATEWAY_EVENT=bootstrap_failed:" + type(exc).__name__, flush=True)
        raise SystemExit(1) from None
