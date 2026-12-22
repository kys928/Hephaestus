"""Small status-only HTTPS adapter for the immutable manual Anvil launcher.

Executed as "python -u -c <this qualified source>" in the pinned image.
No provider credentials, arbitrary commands, shell interpolation or train
operation before an authenticated, single-use start. The external watchdog,
not this process, is responsible for terminating the billable Pod.
"""
import base64
from datetime import datetime, timezone
from decimal import Decimal
from hashlib import sha256
from hmac import compare_digest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import ssl
import subprocess
import sys
import tempfile
import threading

SOURCE = "0cac5f6c272a06f4f5a4872507c9bee287ff4cf6"
MANIFEST_HASH = "83d3bb48012c41aac3b22612858e8f570e59a127d50545ce4c229922ebd37315"
RECOVERY = "b99b7440abf1491a9385245636890aa8097ba021"
ROLES = ("judge", "diagnosis", "planner", "controller", "evaluator")
MAX = 2 * 1024 * 1024
BASE = Path("/opt/anvil-runtime")
LAUNCHER = "/usr/local/bin/anvil-train"

def utc_now():
    return datetime.now(timezone.utc)

def canon(doc):
    return json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()

def verify_baked(root=BASE, launcher=LAUNCHER):
    manifest = json.loads((root / "runtime.json").read_bytes())
    if (sha256(canon(manifest)).hexdigest() != MANIFEST_HASH
            or manifest["source_commit"] != SOURCE
            or manifest["schema"] != "anvil.ctde-baked-runtime.v1"
            or not os.access(launcher, os.X_OK)
            or not (root/"source/scripts/anvil_ctde_manual_train.py").is_file()
            or sha256((root/"source/requirements-anvil-live.lock").read_bytes()).hexdigest() != manifest["lock_sha256"]):
        raise PermissionError("immutable worker differs")
    return MANIFEST_HASH

def deadline_and_rate(env):
    deadline = datetime.fromisoformat(env["ANVIL_RESUME_DEADLINE"])
    if deadline.tzinfo is None or not 0 < (deadline-utc_now()).total_seconds() <= 7200:
        raise PermissionError("invalid bounded worker deadline")
    rate = Decimal(env["ANVIL_RESUME_RATE"])
    if not rate.is_finite() or not 0 < rate <= Decimal("2.80"):
        raise PermissionError("invalid worker rate")
    return deadline, rate

EXCLUDED_REGIONS = ("EU-CZ-1",)
def valid_region(region):
    return (isinstance(region, str) and re.fullmatch(r"[A-Z0-9]{2,8}(?:-[A-Z0-9]{1,12}){1,4}", region) is not None
            and region not in EXCLUDED_REGIONS)

# The baked launcher uses region only as receipt metadata, but argparse
# hard-codes an obsolete list. Preserve the entire immutable training program:
# verify its exact Git blob before adapting only that single parser option
# in memory. The controller and watchdog still independently admit the live
# catalog region, bind it to the request and compare the actual provider Pod.
REGION_NEUTRAL_LAUNCHER = r'''
import hashlib, os, re, sys
from pathlib import Path
p = Path("/opt/anvil-runtime/source/scripts/anvil_ctde_manual_train.py")
raw = p.read_bytes()
if hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest() != "27f751832a8abaa00296c0073febcae6c4f6f1ac":
    raise PermissionError("pinned manual launcher source differs")
if sys.argv.count("--region") != 1:
    raise PermissionError("exact region required")
region = sys.argv[sys.argv.index("--region")+1]
if not re.fullmatch(r"[A-Z0-9]{2,8}(?:-[A-Z0-9]{1,12}){1,4}", region) or region == "EU-CZ-1":
    raise PermissionError("worker region invalid or excluded")
before = b'parser.add_argument("--region",choices=["EU-CZ-1","EUR-IS-1","EUR-IS-2"])'
after = b'parser.add_argument("--region",choices=[region])'
if raw.count(before) != 1:
    raise PermissionError("pinned parser option absent or ambiguous")
# Same original filename, module search paths and offline environment as
# anvil-train. No persisted file or recovery/optimizer code is modified.
sys.path[:0] = ["/opt/anvil-runtime/source/src","/opt/anvil-runtime/source/scripts","/opt/anvil-runtime/overlay"]
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1")
sys.argv[0] = str(p)
exec(compile(raw.replace(before, after, 1), str(p), "exec"), {"__name__":"__main__", "__file__":str(p), "region":region})
'''

def command(deadline, rate, region):
    if not valid_region(region):
        raise PermissionError("worker region outside approved scope")
    return [sys.executable, "-u", "-c", REGION_NEUTRAL_LAUNCHER, "--run", "--resume", "--retain", "--recovery-id", RECOVERY,
            "--deadline", deadline.isoformat(), "--rate-usd", str(rate), "--max-usd", "6",
            "--region", region]

def child_environment(env):
    # Explicitly drop controller/gateway and infrastructure credentials, even
    # if accidentally injected by the provider. No generic secret propagation.
    keep = ("PATH", "HOME", "LANG", "LC_ALL", "LD_LIBRARY_PATH", "CUDA_HOME",
            "CUDA_PATH", "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES",
            "NVIDIA_DRIVER_CAPABILITIES", "RUNPOD_POD_ID", "PYTHONPATH",
            "PYTHONDONTWRITEBYTECODE", "PYTHONNOUSERSITE", "HF_HUB_OFFLINE",
            "TRANSFORMERS_OFFLINE", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")
    return {key:env[key] for key in keep if key in env}

class Worker:
    def __init__(self, pod, deadline, rate, env, *, popen=subprocess.Popen, clock=utc_now):
        if not re.fullmatch(r"[A-Za-z0-9]{4,40}", pod):
            raise PermissionError("invalid Pod identity")
        self.pod, self.deadline, self.rate = pod, deadline, rate
        self.region = env.get("ANVIL_RESUME_REGION")
        if not valid_region(self.region):
            raise PermissionError("worker region outside approved scope")
        self.env = child_environment(env)
        self.env["RUNPOD_POD_ID"] = pod
        self.popen, self.clock = popen, clock
        self.lock = threading.Lock()
        self.state = "ready"
        self.stage = None
        self.recovered, self.persisted, self.sealed = set(), set(), set()
        self.scope = self.result = None
        self.error = self.returncode = None
        self.worker_exception = None
        self.frames = []

    def snapshot(self):
        with self.lock:
            return dict(pod_id=self.pod, manifest_hash=MANIFEST_HASH, state=self.state,
                        stage=self.stage, recovered=sorted(self.recovered),
                        persisted=sorted(self.persisted), sealed=sorted(self.sealed),
                        error=self.error, returncode=self.returncode,
                        worker_exception=self.worker_exception,frames=list(self.frames))

    def packet(self):
        with self.lock:
            if self.state != "complete" or self.returncode != 0:
                raise PermissionError("worker has no complete receipt")
            return {"scope":self.scope, "result":self.result}

    def start(self):
        with self.lock:
            if self.state != "ready" or self.clock() >= self.deadline:
                return False
            self.state = "running"
            # One state transition before spawning. A lost HTTP acknowledgement
            # is resolved by status polling, never another start request.
            threading.Thread(target=self._run, daemon=True).start()
            return True

    def _line(self, raw):
        if len(raw) > MAX:
            raise ValueError("worker output line exceeds ceiling")
        with self.lock:
            for prefix, field in ((b"MANUAL_TRAINING_SCOPE=", "scope"), (b"CTDE_SEQUENTIAL_REAL_RESULT=", "result")):
                if raw.startswith(prefix):
                    if getattr(self, field) is not None:
                        raise PermissionError("duplicate worker receipt")
                    value = json.loads(raw[len(prefix):])
                    if not isinstance(value, dict):
                        raise PermissionError("invalid worker receipt")
                    setattr(self, field, value)
                    return
            if raw.startswith(b"ANVIL_WORKER_STAGE="):
                value = raw.split(b"=", 1)[1].strip().decode("ascii", errors="ignore")
                if re.fullmatch(r"[a-z0-9_]{1,80}", value): self.stage = value
            for prefix, field in ((b"ANVIL_TRAINING_ROLE_RECOVERED=", self.recovered),
                                  (b"ANVIL_TRAINING_ROLE_PERSISTED=", self.persisted),
                                  (b"ANVIL_TRAINING_ROLE_SEALED=", self.sealed)):
                if raw.startswith(prefix):
                    role = raw[len(prefix):].strip().decode("ascii", errors="ignore")
                    if role in ROLES: field.add(role)
            if raw.startswith(b"ANVIL_WORKER_EXCEPTION="):
                value=raw.split(b"=",1)[1].strip().decode("ascii",errors="ignore")
                if re.fullmatch(r"[A-Za-z_]{1,60}:[a-z_]{1,60}",value): self.worker_exception=value
            if raw.startswith(b"ANVIL_WORKER_FRAME="):
                value=raw.split(b"=",1)[1].strip().decode("ascii",errors="ignore")
                if re.fullmatch(r"[A-Za-z0-9_]{1,80}\.py:[0-9]{1,7}:[A-Za-z0-9_<>]{1,80}",value) and len(self.frames)<12:
                    self.frames.append(value)
            # Do not publish arbitrary worker output, prompts or exception texts.

    def _run(self):
        proc = None
        try:
            if self.clock() >= self.deadline:
                raise TimeoutError("worker deadline expired before process start")
            proc = self.popen(command(self.deadline, self.rate, self.region), env=self.env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, start_new_session=True)
            while True:
                line = proc.stdout.readline(MAX+1)
                if not line: break
                self._line(line)
            code = proc.wait(timeout=15)
            with self.lock:
                self.returncode = code
                if code == 0 and self.scope is not None and self.result is not None:
                    if len(canon({"scope":self.scope,"result":self.result})) > MAX:
                        raise ValueError("worker packet exceeds ceiling")
                    self.state = "complete"
                else:
                    self.state, self.error = "failed", "worker_exit_or_missing_receipt"
        except Exception as exc:
            with self.lock:
                self.state, self.error = "failed", type(exc).__name__
        finally:
            if proc is not None and proc.poll() is None:
                # The manual launcher normally kills its worker at its own
                # deadline. A hard Pod teardown covers a lost parent/child.
                proc.kill()
                try: proc.wait(timeout=10)
                except subprocess.TimeoutExpired: pass

def handler(worker, token):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_): pass

        def _send(self, status, value):
            data = canon(value)
            if len(data) > MAX:
                status, data = 500, b'{"error":"size"}'
            self.send_response(status)
            self.send_header("Content-Type","application/json")
            self.send_header("Content-Length",str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _authorized(self):
            if not compare_digest(self.headers.get("Authorization",""), "Bearer "+token):
                self._send(401,{"error":"unauthorized"})
                return False
            return True

        def do_GET(self):
            if not self._authorized(): return
            if self.path == "/health": self._send(200,{"status":"ready"})
            elif self.path == "/status": self._send(200,worker.snapshot())
            elif self.path == "/result":
                try: packet = worker.packet()
                except PermissionError: self._send(409,{"error":"incomplete"})
                else: self._send(200,packet)
            else: self._send(404,{"error":"route"})

        def do_POST(self):
            if not self._authorized(): return
            if self.path != "/start" or self.headers.get("Content-Length") != "2" or self.rfile.read(2) != b"{}":
                self._send(400,{"error":"invalid start"})
                return
            if worker.start(): self._send(202,{"accepted":True})
            else: self._send(409,{"accepted":False})
    return Handler

def main():
    verify_baked()
    if sys.argv[1:] == ["--verify-only"]:
        print("ANVIL_RESUME_BAKED_GATEWAY_VERIFY=PASS")
        return
    if len(sys.argv) == 3 and sys.argv[1] == "--verify-region" and valid_region(sys.argv[2]):
        subprocess.run([sys.executable, "-u", "-c", REGION_NEUTRAL_LAUNCHER, "--check", "--region", sys.argv[2]],
                       check=True, env=child_environment(os.environ))
        print("ANVIL_RESUME_REGION_COMPATIBILITY_CHECK=PASS")
        return
    if sys.argv[1:]:
        raise PermissionError("unexpected gateway arguments")
    token = os.environ.pop("ANVIL_RESUME_TOKEN")
    if not re.fullmatch(r"[a-f0-9]{64}",token):
        raise PermissionError("invalid session token")
    deadline, rate = deadline_and_rate(os.environ)
    worker = Worker(os.environ["RUNPOD_POD_ID"],deadline,rate,os.environ)
    with tempfile.TemporaryDirectory(prefix="anvil-resume-tls-") as root:
        cert,key = Path(root)/"cert.pem",Path(root)/"key.pem"
        cert.write_bytes(base64.b64decode(os.environ.pop("ANVIL_TLS_CERT_B64"),validate=True))
        key.write_bytes(base64.b64decode(os.environ.pop("ANVIL_TLS_KEY_B64"),validate=True))
        key.chmod(0o600)
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.minimum_version=ssl.TLSVersion.TLSv1_2
        context.load_cert_chain(cert,key)
        with ThreadingHTTPServer(("0.0.0.0",8787),handler(worker,token)) as server:
            server.socket=context.wrap_socket(server.socket,server_side=True)
            server.timeout=1
            while utc_now() < deadline:
                server.handle_request()
            # External watchdog still owns resource termination.

if __name__ == "__main__":
    main()

