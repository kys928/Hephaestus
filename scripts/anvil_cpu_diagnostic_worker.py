"""Read-only, deliberately time-limited CPU diagnostic; no downloads or writes."""
import hashlib
import json
import os
import time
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
            if elapsed >= 120:
                SILENT = True
                return
            REPORT["heartbeat_seq"] += 1
            REPORT["elapsed_seconds"] = round(elapsed, 2)
            REPORT["fault_pending"] = elapsed >= 90
            line = "ANVIL_CPU_STAGE_EVENT=" + json.dumps(REPORT, sort_keys=True, separators=(",", ":"))
        print(line, flush=True)
        time.sleep(10)

def main():
    print("ANVIL_GATEWAY_EVENT=bootstrap_entered", flush=True)
    if any(k in os.environ for k in ("RUNPOD_API_KEY", "RUNPOD_S3_SECRET_ACCESS_KEY", "HF_TOKEN", "GITHUB_TOKEN")):
        raise PermissionError("control credential in worker")
    try:
        server = ThreadingHTTPServer(("0.0.0.0", 8787), Handler)
        Thread(target=server.serve_forever, daemon=True).start()
        print("ANVIL_GATEWAY_EVENT=listener_bound", flush=True)
    except OSError:
        pass
    Thread(target=heartbeat, daemon=True).start()
    try:
        scan()
    except Exception as exc:
        with LOCK:
            REPORT["status"] = "failed"
            REPORT["error_type"] = type(exc).__name__
    while True:
        time.sleep(5)

if __name__ == "__main__":
    main()
