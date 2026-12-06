"""One explicitly authorized CPU-only inventory, dual-channel telemetry and silence test."""
import json
import os
import sys
import time
from pathlib import Path
from datetime import datetime, timezone, timedelta
from decimal import Decimal
from hashlib import sha256
from secrets import token_hex
from tempfile import TemporaryDirectory
from concurrent.futures import ThreadPoolExecutor

import anvil_global_audit_control as audit
from anvil_ctde_sequential_control import provider_for, mailbox
from anvil_parallel_stage_control import observe_worker_logs, valid_report
from hephaestus.providers.runpod.anvil_live_lease import AnvilPodIdentity, GLOBAL
from hephaestus.providers.runpod.global_volume import GlobalVolumeConfig
from hephaestus.providers.runpod.anvil_live_startup import gateway_launch, cpu_gateway_launch, startup_log_signals, CPU_CONTROL_ENV_KEYS, cpu_isolated_gateway_launch
from hephaestus.providers.runpod.anvil_live_transport import AnvilGatewayClient, DirectAnvilGatewayClient, new_session_tls
from hephaestus.providers.runpod.cost_intelligence import usd
from hephaestus.schemas.anvil_ctde import digest
from hephaestus.storage.verified import canonical_bytes

ROOT = Path(__file__).resolve().parents[1]
BASE = "hephaestus-cpu-diag"
LEASE = 600
SILENCE = 180
MAX_RATE = Decimal(".15")
DISK_ALLOWANCE = Decimal(".01")
MOUNTS = GlobalVolumeConfig(GLOBAL).mounts()
MANIFEST_REF = "sha256:8733d63099a9922863416cf50ad612cc3c3fcafd63404dc8c931f4cf92a63885"
ROLES = ("controller", "evaluator", "judge")
SCOPE = {"schema": "anvil.cpu.diagnostic.v1", "campaign": "20261205-qualification-05",
         "max_pods": 1, "seconds": LEASE, "max_usd": "0.025", "region": "EU-CZ-1",
         "cpu": "cpu3c", "vcpus": 2, "disk": 5, "mounts": MOUNTS, "silence_seconds": SILENCE,
         "downloads": False, "global_writes": False, "gpu": False, "startup_audit": True, "isolated_reexec": True, "transport": "native_and_direct_tls"}
PLAN = digest(SCOPE)

class Identity(AnvilPodIdentity):
    @property
    def name(self):
        return BASE + "-" + self.operation_id[:32]

def now():
    return datetime.now(timezone.utc)

def check(identity, pod):
    identity.owned(pod)
    c = pod.get("cpu") or {}
    if not (c.get("id") == "cpu3c" and c.get("vcpuCount") == 2 and not pod.get("gpu")
            and pod.get("cloud") == "SECURE" and pod.get("dataCenterId") == "EU-CZ-1"
            and pod.get("mounts") == MOUNTS and pod.get("disk") == 5
            and 0 < usd(pod.get("costPerHr", pod.get("cost"))) <= MAX_RATE - DISK_ALLOWANCE):
        raise PermissionError("diagnostic Pod placement or price differs")
    return pod

def manifest():
    m = json.loads((ROOT / "configs/models/anvil_sequential_model_files.json").read_bytes())
    if digest(m) != MANIFEST_REF:
        raise PermissionError("model manifest differs")
    return {r: m[r] for r in ROLES}

def validate_inventory(inv, m):
    if not isinstance(inv, dict) or inv.get("mount_verified") is not True or inv.get("payload_hashes_verified") is not False:
        return False
    expected = {(r, n): f["bytes"] for r in ROLES for n, f in m[r]["files"].items()}
    rows = inv.get("files")
    if not isinstance(rows, list) or len(rows) != len(expected):
        return False
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            return False
        key = (row.get("role"), row.get("file"))
        if key in seen or key not in expected or row.get("expected_bytes") != expected[key]:
            return False
        seen.add(key)
        size, state = row.get("observed_bytes"), row.get("state")
        if state == "size_match":
            if size != expected[key]:
                return False
        elif state == "size_mismatch":
            if type(size) is not int or size < 0 or size == expected[key]:
                return False
        elif state not in ("missing", "invalid_type") or size is not None:
            return False
    receipt = inv.get("receipt")
    return isinstance(receipt, dict) and type(receipt.get("present")) is bool

def audit_passed(a):
    return (isinstance(a, dict) and a.get("credential_clean") is True
            and all(a.get(k) is True for k in ("scratch_ok", "global_mount", "loopback_ok", "python_pip", "hf_https", "pypi_https", "pinned_dependencies", "isolated_reexec")))

def new_channel():
    return {"last_seq": 0, "fresh_reports": 0, "inventory": None, "fault_pending_seen": False, "startup_audit": None}

def accept(channel, report, m):
    if not (valid_report(report) and report.get("diagnostic") == SCOPE["schema"]
            and type(report.get("heartbeat_seq")) is int and 1 <= report["heartbeat_seq"] <= 18
            and type(report.get("fault_pending")) is bool):
        return False
    if report["heartbeat_seq"] <= channel["last_seq"]:
        return False
    inv = report.get("inventory")
    if inv is not None and not validate_inventory(inv, m):
        raise ValueError("invalid inventory evidence")
    channel["last_seq"] = report["heartbeat_seq"]
    channel["fresh_reports"] += 1
    if inv is not None:
        channel["inventory"] = inv
    if report.get("startup_audit") is not None:
        channel["startup_audit"] = report["startup_audit"]
    if report["fault_pending"]:
        channel["fault_pending_seen"] = True
    if report["status"] == "failed":
        raise RuntimeError("diagnostic worker failed: " + str(report.get("error_type", "unknown"))[:50])
    return True

def qualified(channels, elapsed, http_503):
    a, b = channels["native"], channels["direct"]
    return (SILENCE <= elapsed <= SILENCE + 45 and http_503
            and all(c["fresh_reports"] >= 3 and c["inventory"] is not None and c["fault_pending_seen"] for c in (a, b))
            and a["inventory"] == b["inventory"]
            and a.get("startup_audit") == b.get("startup_audit")
            and audit_passed(a.get("startup_audit")))

def proxy_observation(client):
    try:
        return {"report": client.request("/report"), "http_status": 200}
    except (OSError, ValueError, TimeoutError) as exc:
        return {"report": None, "http_status": getattr(exc, "code", None), "error_type": type(exc).__name__}

def observe(client, pid, read, deadline, m):
    channels = {k: new_channel() for k in ("native", "direct")}
    last = time.monotonic()
    http_503 = False
    result = {"qualified": False, "channels": channels, "silence_timeout_seconds": None,
              "direct_503_after_fault": False, "startup_signals": []}
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            while now() < deadline:
                read()
                native = pool.submit(observe_worker_logs, pid, deadline)
                direct = pool.submit(proxy_observation, client)
                observations = {"native": native.result(), "direct": direct.result()}
                for key, obs in observations.items():
                    report = obs.pop("report", None)
                    if key == "native" and obs.get("bootstrap_failure") is not None:
                        result["bootstrap_failure"] = obs["bootstrap_failure"]
                        print("ANVIL_CPU_DIAG_BOOTSTRAP_FAILURE=" + json.dumps(result["bootstrap_failure"], sort_keys=True), flush=True)
                        raise RuntimeError("structured CPU bootstrap failure")
                    if key == "direct" and obs.get("http_status") == 503 and channels[key]["fault_pending_seen"]:
                        http_503 = True
                    fresh = accept(channels[key], report, m)
                    if fresh:
                        last = time.monotonic()
                    print("ANVIL_CPU_DIAG_OBSERVATION=" + json.dumps({"channel": key, "fresh": fresh,
                        "last_seq": channels[key]["last_seq"], "fault_pending_seen": channels[key]["fault_pending_seen"],
                        "transport": obs}, sort_keys=True), flush=True)
                elapsed = time.monotonic() - last
                if elapsed >= SILENCE:
                    result["silence_timeout_seconds"] = round(elapsed, 2)
                    result["direct_503_after_fault"] = http_503
                    result["qualified"] = qualified(channels, elapsed, http_503)
                    break
                time.sleep(3)
    except Exception as exc:
        result["observation_error"] = type(exc).__name__
    if not result["qualified"]:
        result["startup_signals"] = startup_log_signals(pid, os.environ["RUNPOD_API_KEY"], deadline)
    return result

def guard():
    for k, v in {"GITHUB_REPOSITORY": "kys928/Hephaestus", "GITHUB_REF": "refs/heads/feature/anvil-integration",
                 "GITHUB_ACTOR": "kys928", "GITHUB_EVENT_NAME": "push", "GITHUB_RUN_ATTEMPT": "1"}.items():
        if os.environ.get(k) != v:
            raise PermissionError("fresh authorized activation required")

def main(mode):
    guard()
    marker = os.environ["GITHUB_SHA"]
    identity = Identity(marker)
    box = mailbox(marker)
    with TemporaryDirectory() as tmp:
        provider = provider_for("EU-CZ-1", Path(tmp))
        if mode == "prime":
            if identity.discover(provider) or box.allocation_intent(PLAN):
                raise PermissionError("diagnostic already consumed")
            print("WATCHDOG_READY=true", flush=True)
            return
        known = set()
        if mode == "watch":
            jobs = audit.read_json(audit.GITHUB + "/actions/runs/" + os.environ["GITHUB_RUN_ID"] + "/jobs", os.environ["GITHUB_TOKEN"])["jobs"]
            start = datetime.fromisoformat(next(j["started_at"] for j in jobs if j["name"] == "watchdog" and j["status"] == "in_progress").replace("Z", "+00:00"))
            try:
                while now() < start + timedelta(seconds=LEASE-60):
                    rows = identity._known_live(provider, known)
                    if rows:
                        if len(rows) != 1 or not box.allocation_intent(PLAN):
                            raise PermissionError("unexpected diagnostic resource")
                        check(identity, rows[0])
                    try:
                        terminal = box.read_message("terminal-request")
                    except FileNotFoundError:
                        terminal = None
                    if terminal and terminal.get("cleanup"):
                        known.update(terminal.get("known", []))
                        break
                    time.sleep(5)
            finally:
                clean = identity.cleanup(provider, known_ids=known)
                report = {"activation": marker, "plan_ref": PLAN, "cleanup": clean, "known": sorted(known)}
                box.publish_message("terminal-review", report)
                print("ANVIL_CPU_DIAG_WATCHDOG=" + json.dumps(report, sort_keys=True), flush=True)
            return
        if mode != "controller":
            raise ValueError("unrecognized mode")
        result = None
        failure = None
        stage = "preflight"
        try:
            audit.WATCHDOG_FILE = "anvil-cpu-diagnostic-watchdog.yml"
            hard = audit.active_watchdog(marker, lease_seconds=LEASE)
            deadline = hard - timedelta(seconds=90)
            if (deadline - now()).total_seconds() < 350:
                raise TimeoutError("insufficient remaining bounded diagnostic lease")
            if identity.discover(provider) or box.allocation_intent(PLAN):
                raise PermissionError("diagnostic already consumed")
            audit.audited_cpu_price(provider)
            m = manifest()
            token = token_hex(32)
            print("::add-mask::" + token, flush=True)
            source = (ROOT / "scripts/anvil_cpu_diagnostic_worker.py").read_text().replace("__EMBEDDED_MANIFEST__", repr(m), 1)
            compile(source, "cpu-diagnostic-worker", "exec")
            _, cmd = cpu_isolated_gateway_launch(source.encode())
            certificate, tls = new_session_tls(deadline)
            print("::add-mask::" + tls["ANVIL_TLS_KEY_B64"], flush=True)
            box.consume_allocation(PLAN, {"schema": "anvil.first-live-allocation-intent.v1", "plan_ref": PLAN,
                                         "activation": marker, "placement": SCOPE, "deadline": deadline.isoformat()})
            body = {"name": BASE, "cpu": {"id": "cpu3c", "vcpuCount": 2}, "cloud": "SECURE",
                    "dataCenterIds": ["EU-CZ-1"], "image": "python:3.12-slim", "disk": 5, "mounts": MOUNTS,
                    "ports": ["8787/tcp"], "entrypoint": [], "cmd": ["python", "-c"] + cmd,
                    "env": {"ANVIL_LIVE_ACTIVATION": marker, "ANVIL_STAGE_TOKEN": token, **tls, **{k: "" for k in CPU_CONTROL_ENV_KEYS}}}
            stage = "provider_create"
            pod = provider._create_pod(body, operation_id=marker)
            pid = identity.owned(pod)
            known.add(pid)
            print("ANVIL_CPU_DIAG_POD=" + pid, flush=True)
            def read():
                return check(identity, provider.get_pod(pid))
            stage = "provider_admission"
            admitted = read()
            env = admitted.get("env") or {}
            print("ANVIL_CPU_PROVIDER_ENV=" + json.dumps({k: {"present": k in env, "nonempty": bool(env.get(k)), "matches_controller": bool(env.get(k)) and env.get(k) == os.environ.get(k)} for k in CPU_CONTROL_ENV_KEYS}, sort_keys=True), flush=True)
            if any(env.get(k) and env.get(k) == os.environ.get(k) for k in CPU_CONTROL_ENV_KEYS):
                raise PermissionError("controller credential present in provider metadata")
            stage = "dual_channel_fault_test"
            result = observe(DirectAnvilGatewayClient(pid, token, deadline, certificate, read), pid, read, deadline, m)
            if not result["qualified"]:
                raise RuntimeError("diagnostic qualification failed")
        except Exception as exc:
            failure = {"stage": stage, "type": type(exc).__name__}
        finally:
            clean = identity.cleanup(provider, known_ids=known)
            report = {"activation": marker, "plan_ref": PLAN, "known": sorted(known), "cleanup": clean,
                      "failure": failure, "result": result, "scope": SCOPE}
            box.publish_message("terminal-request", report)
            print("ANVIL_CPU_DIAG_TERMINAL=" + json.dumps(report, sort_keys=True), flush=True)
            (Path(os.environ["RUNNER_TEMP"]) / "anvil-cpu-diagnostic.json").write_bytes(canonical_bytes(report))
        if failure or not clean:
            raise SystemExit(1)

if __name__ == "__main__":
    main(sys.argv[1])
