"""Read-only, deliberately time-limited CPU diagnostic; no downloads or writes."""
import hashlib
import json
import os
import time
import shutil
import sys
import subprocess
import urllib.request
import urllib.error
import tempfile
import ssl
from base64 import b64decode
from pathlib import Path
from hmac import compare_digest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread, Lock

M = __EMBEDDED_MANIFEST__
TOKEN = os.environ["ANVIL_STAGE_TOKEN"]
ROOT = Path("/workspace-global")
PREFIX = ROOT / "anvil-base-models-v1-8733d63099a99228"
TOTAL = 32101346632
ROLES = ("controller", "evaluator", "judge")
START = time.monotonic()
LOCK = Lock()
REPORT = {"diagnostic": "anvil.cpu.diagnostic.v1", "status": "running", "phase": "startup",
          "expected_bytes": TOTAL, "published_bytes": 0, "elapsed_seconds": 0,
          "heartbeat_seq": 0, "inventory": None, "fault_pending": False}
SILENT = False
FAULT_AT = 180.0
CONTROL_KEYS = ("RUNPOD_API_KEY", "RUNPOD_S3_SECRET_ACCESS_KEY", "HF_TOKEN", "GITHUB_TOKEN")

def scan():
    if not ROOT.is_mount() or ROOT.is_symlink():
        raise RuntimeError("Global mount missing")
    if set(M) != set(ROLES) or sum(f["bytes"] for r in ROLES for f in M[r]["files"].values()) != TOTAL:
        raise ValueError("manifest mismatch")
    rows = []
    for r in ROLES:
        spec = M[r]
        root = PREFIX / ("models--" + spec["model_id"].replace("/", "--")) / "snapshots" / spec["revision"]
        for n, f in sorted(spec["files"].items()):
            p = root / n
            if Path(n).name != n or not p.resolve().is_relative_to(ROOT.resolve()):
                raise ValueError("unsafe inventory path")
            state, size = "missing", None
            if p.is_symlink():
                state = "invalid_type"
            elif p.exists():
                if not p.is_file():
                    state = "invalid_type"
                else:
                    size = p.stat().st_size
                    state = "size_match" if size == f["bytes"] else "size_mismatch"
            rows.append({"role": r, "file": n, "expected_bytes": f["bytes"], "observed_bytes": size, "state": state})
    marker = PREFIX / "CACHE_READY.json"
    marker_info = {"present": marker.is_file() and not marker.is_symlink(), "sha256": None}
    if marker_info["present"] and marker.stat().st_size <= 8192:
        marker_info["sha256"] = hashlib.sha256(marker.read_bytes()).hexdigest()
    with LOCK:
        REPORT["inventory"] = {"mount_verified": True, "files": rows, "receipt": marker_info,
                               "payload_hashes_verified": False}
        REPORT["phase"] = "final_readback"

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass
    def do_GET(self):
        if not compare_digest(self.headers.get("Authorization", ""), "Bearer " + TOKEN):
            self.send_error(404)
            return
        if self.path not in ("/health", "/report"):
            self.send_error(404)
            return
        with LOCK:
            silent = SILENT
            doc = {"status": "ready"} if self.path == "/health" else dict(REPORT)
        if silent:
            self.send_error(503)
            return
        raw = json.dumps(doc, sort_keys=True).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

def heartbeat():
    global SILENT
    while True:
        with LOCK:
            elapsed = time.monotonic() - START
            if elapsed >= FAULT_AT:
                SILENT = True
                return
            REPORT["heartbeat_seq"] += 1
            REPORT["elapsed_seconds"] = round(elapsed, 2)
            REPORT["fault_pending"] = elapsed >= FAULT_AT - 30
            line = "ANVIL_CPU_STAGE_EVENT=" + json.dumps(REPORT, sort_keys=True, separators=(",", ":"))
        print(line, flush=True)
        time.sleep(10)

def startup_audit():
    global FAULT_AT
    # Trusted stdlib-only diagnostics. Never use a discovered credential.
    presence = {k: {"present": k in os.environ, "nonempty": bool(os.environ.get(k))} for k in CONTROL_KEYS}
    # Empty placeholders are not credentials; strip only empty variables.
    for k in CONTROL_KEYS:
        if k in os.environ and not os.environ[k]:
            del os.environ[k]
    clean = not any(k in os.environ for k in CONTROL_KEYS)
    result = {"control_env_presence": presence, "credential_clean": clean,
              "global_mount": ROOT.is_mount() and not ROOT.is_symlink(),
              "scratch_ok": False, "loopback_ok": False, "python_pip": False,
              "hf_https": False, "pypi_https": False, "inventory_error": None,
              "python_version": list(sys.version_info[:3]), "scratch_free_bytes": None,
              "pinned_dependencies": False, "isolated_reexec": False, "isolation": None}
    try:
        evidence = json.loads(os.environ["ANVIL_ISOLATION_EVIDENCE"])
        result["isolation"] = evidence
        result["isolated_reexec"] = (evidence["schema"] == "anvil.cpu.isolation.v1"
                                    and evidence["allowlist_reexec"] is True
                                    and clean and sys.flags.isolated == 1)
    except (KeyError, ValueError, TypeError):
        pass
    try:
        result["scratch_free_bytes"] = shutil.disk_usage("/tmp").free
        with tempfile.TemporaryFile(dir="/tmp") as f:
            f.write(b"anvil-probe")
            f.seek(0)
            result["scratch_ok"] = f.read() == b"anvil-probe"
    except OSError:
        pass
    try:
        # Fixed localhost request, never sends a control credential.
        req = urllib.request.Request("https://127.0.0.1:8787/health", headers={"Authorization": "Bearer " + TOKEN})
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        context.check_hostname = False
        context.verify_mode = ssl.CERT_REQUIRED
        context.load_verify_locations(cadata=b64decode(os.environ["ANVIL_TLS_CERT_B64"]).decode("ascii"))
        with urllib.request.build_opener(urllib.request.ProxyHandler({}), urllib.request.HTTPSHandler(context=context)).open(req, timeout=3) as r:
            result["loopback_ok"] = json.loads(r.read(1024)) == {"status": "ready"}
    except Exception:
        pass
    try:
        scan()
    except Exception as exc:
        result["inventory_error"] = type(exc).__name__
    # Only the trusted diagnostic runs if a nonempty credential remains.
    # No downloaded code or subprocess inherits a control credential.
    if clean:
        try:
            p = subprocess.run([sys.executable, "-I", "-m", "pip", "--version"],
                               env={"PATH": os.defpath, "HOME": "/tmp", "LANG": "C.UTF-8"},
                               capture_output=True, timeout=10)
            result["python_pip"] = p.returncode == 0
        except Exception:
            pass
    # Public network probe, no tokens, no redirects outside the requested hosts.
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            return None
    def probe(url):
        try:
            req = urllib.request.Request(url, method="HEAD")
            with urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect()).open(req, timeout=8) as r:
                return 200 <= r.status < 400
        except urllib.error.HTTPError as e:
            return 300 <= e.code < 400
        except Exception:
            return False
    result["hf_https"] = probe("https://huggingface.co/")
    result["pypi_https"] = probe("https://pypi.org/simple/pip/")
    if result["isolated_reexec"] and result["python_pip"] and result["pypi_https"]:
        # Disposable real dependency install and import, no model downloads.
        try:
            with tempfile.TemporaryDirectory(prefix="anvil-deps-") as target:
                child_env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": target, "LANG": "C.UTF-8"}
                p = subprocess.run([sys.executable, "-I", "-m", "pip", "--isolated", "install",
                                    "--disable-pip-version-check", "--no-cache-dir", "--only-binary=:all:",
                                    "--index-url", "https://pypi.org/simple", "--target", target,
                                    "huggingface-hub==1.33.0", "hf-xet==1.8.0"],
                                   env=child_env, capture_output=True, timeout=85)
                if p.returncode == 0:
                    cmd = ("import sys;sys.path.insert(0,sys.argv[1]);"
                           "import huggingface_hub,hf_xet;"
                           "from importlib.metadata import version;"
                           "assert version('huggingface-hub')=='1.33.0' and version('hf-xet')=='1.8.0'")
                    q = subprocess.run([sys.executable, "-I", "-c", cmd, target],
                                       env=child_env, capture_output=True, timeout=15)
                    result["pinned_dependencies"] = q.returncode == 0
        except Exception:
            pass
    with LOCK:
        REPORT["startup_audit"] = result
        REPORT["phase"] = "final_readback"
        FAULT_AT = max(60.0, min(180.0, time.monotonic() - START + 40.0))
    return result

def main():
    print("ANVIL_GATEWAY_EVENT=bootstrap_entered", flush=True)
    # This process is the trusted, fixed diagnostic, not the staging/training
    # worker. It may inspect presence-only metadata even when admission fails.
    try:
        server = ThreadingHTTPServer(("0.0.0.0", 8787), Handler)
        with tempfile.TemporaryDirectory(prefix="anvil-tls-") as directory:
            cert, key = Path(directory)/"cert.pem", Path(directory)/"key.pem"
            cert.write_bytes(b64decode(os.environ["ANVIL_TLS_CERT_B64"], validate=True))
            key.touch(mode=0o600)
            key.write_bytes(b64decode(os.environ["ANVIL_TLS_KEY_B64"], validate=True))
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            context.minimum_version = ssl.TLSVersion.TLSv1_2
            context.load_cert_chain(cert, key)
            server.socket = context.wrap_socket(server.socket, server_side=True)
        del os.environ["ANVIL_TLS_KEY_B64"]
        Thread(target=server.serve_forever, daemon=True).start()
        print("ANVIL_GATEWAY_EVENT=listener_bound", flush=True)
    except OSError:
        pass
    Thread(target=heartbeat, daemon=True).start()
    startup_audit()
    while True:
        time.sleep(5)

if __name__ == "__main__":
    main()
