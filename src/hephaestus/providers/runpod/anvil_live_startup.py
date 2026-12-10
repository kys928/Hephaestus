"""Bounded, sanitized startup diagnostics. No execution POST or provider mutation."""
from base64 import b64encode
from datetime import datetime, timezone
import errno
import json
import re
import socket
import ssl
from time import monotonic
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener
import zlib

from hephaestus.providers.runpod.anvil_live_transport import NoRedirect


def gateway_launch(source):
    payload = b64encode(zlib.compress(source, 9)).decode()
    code = f"import base64,zlib;exec(zlib.decompress(base64.b64decode('{payload}')))"
    # Explicit override: no dependence on empty-list/default ENTRYPOINT semantics.
    return ["python", "-u", "-c"], [code]



CPU_CONTROL_ENV_KEYS = ("RUNPOD_API_KEY", "RUNPOD_S3_SECRET_ACCESS_KEY", "HF_TOKEN", "GITHUB_TOKEN")


def cpu_gateway_launch(source):
    """Wrap CPU bootstrap itself, including imports and thread creation.

    Retain exception class and bounded frame metadata only, never messages,
    source lines, full paths, credentials, or raw provider logs.
    """
    entry, commands = gateway_launch(source)
    wrapped = (
        "try:\n " + commands[0] + "\n"
        "except Exception as exc:\n"
        " import json, os, re, traceback\n"
        " frames=[]\n"
        " for f in traceback.extract_tb(exc.__traceback__)[-8:]:\n"
        "  name=os.path.basename(f.filename)\n"
        "  if name=='<string>' or re.fullmatch(r'[A-Za-z0-9_]{1,80}\\.py',name):\n"
        "   if re.fullmatch(r'[A-Za-z0-9_<>]{1,80}',f.name) and 0<f.lineno<10000000:\n"
        "    frames.append([name,f.lineno,f.name])\n"
        " kind=type(exc).__name__\n"
        " if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]{0,79}',kind):kind='UnknownException'\n"
        " doc={'schema':'anvil.cpu.bootstrap-failure.v1','error_type':kind,'frames':frames}\n"
        " if kind=='PermissionError':\n"
        f"  doc['control_env_presence']={{k:{{'present':k in os.environ,'nonempty':bool(os.environ.get(k))}} for k in {CPU_CONTROL_ENV_KEYS!r}}}\n"
        " print('ANVIL_CPU_BOOTSTRAP_FAILURE='+json.dumps(doc,sort_keys=True),flush=True)\n"
        " raise SystemExit(1) from None\n"
    )
    return entry, [wrapped]



def cpu_isolated_gateway_launch(source):
    """Trusted provider bootstrap; re-exec the actual worker with an allowlist.

    RunPod injects a Pod-scoped RUNPOD_API_KEY even for an empty requested
    value. Never pass that key or other inherited variables to the workload.
    Fail closed on any other nonempty control key or missing provider identity.
    This is process-environment isolation, not a container security sandbox.
    """
    _, commands = cpu_gateway_launch(source)
    inner = commands[0]
    launcher = (
        "import os,sys,re,json\n"
        f"keys={CPU_CONTROL_ENV_KEYS!r}\n"
        "presence={k:{'present':k in os.environ,'nonempty':bool(os.environ.get(k))} for k in keys}\n"
        "if any(os.environ.get(k) for k in keys if k!='RUNPOD_API_KEY'):\n"
        " raise PermissionError('unexpected non-Pod control credential')\n"
        "pod=os.environ.get('RUNPOD_POD_ID','')\n"
        "if os.environ.get('RUNPOD_API_KEY') and not re.fullmatch(r'[A-Za-z0-9]{4,40}',pod):\n"
        " raise PermissionError('provider Pod identity missing')\n"
        "env={'PATH':'/usr/local/bin:/usr/bin:/bin','LANG':'C.UTF-8','HOME':'/tmp'}\n"
        "for k in ('ANVIL_STAGE_TOKEN','ANVIL_LIVE_ACTIVATION'):\n"
        " env[k]=os.environ[k]\n"
        "for k in ('ANVIL_TLS_CERT_B64','ANVIL_TLS_KEY_B64'):\n"
        " if k in os.environ:env[k]=os.environ[k]\n"
        "evidence={'schema':'anvil.cpu.isolation.v1','pre_exec_presence':presence,'provider_identity_present':bool(pod),'allowlist_reexec':True}\n"
        "env['ANVIL_ISOLATION_EVIDENCE']=json.dumps(evidence,sort_keys=True,separators=(',',':'))\n"
        "print('ANVIL_CPU_ISOLATION='+env['ANVIL_ISOLATION_EVIDENCE'],flush=True)\n"
        f"os.execve(sys.executable,[sys.executable,'-I','-u','-c',{inner!r}],env)\n"
    )
    return cpu_gateway_launch(launcher.encode())


def cpu_bootstrap_failure(line):
    """Admit only the fixed, sanitized CPU bootstrap failure envelope."""
    prefix = "ANVIL_CPU_BOOTSTRAP_FAILURE="
    if not isinstance(line, str) or not line.startswith(prefix) or len(line) > 8192:
        return None
    try:
        doc = json.loads(line[len(prefix):])
    except ValueError:
        return None
    if (not isinstance(doc, dict) or set(doc) not in ({"schema", "error_type", "frames"}, {"schema", "error_type", "frames", "control_env_presence"})
            or doc["schema"] != "anvil.cpu.bootstrap-failure.v1"
            or not isinstance(doc["error_type"], str)
            or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,79}", doc["error_type"])
            or not isinstance(doc["frames"], list) or len(doc["frames"]) > 8):
        return None
    for frame in doc["frames"]:
        if not (isinstance(frame, list) and len(frame) == 3
                and isinstance(frame[0], str)
                and (frame[0] == "<string>" or re.fullmatch(r"[A-Za-z0-9_]{1,80}\.py", frame[0]))
                and type(frame[1]) is int and 0 < frame[1] < 10000000
                and isinstance(frame[2], str) and re.fullmatch(r"[A-Za-z0-9_<>]{1,80}", frame[2])):
            return None
    if "control_env_presence" in doc:
        presence = doc["control_env_presence"]
        if (doc["error_type"] != "PermissionError" or not isinstance(presence, dict)
                or set(presence) != set(CPU_CONTROL_ENV_KEYS)):
            return None
        for state in presence.values():
            if (not isinstance(state, dict) or set(state) != {"present", "nonempty"}
                    or type(state["present"]) is not bool or type(state["nonempty"]) is not bool
                    or (state["nonempty"] and not state["present"])):
                return None
    return doc


def health_probe(client):
    try:
        result = client.request("/health")
    except HTTPError as exc:
        code = exc.code
        reason = ("http_authentication_or_permission" if code in (401, 403)
                  else "http_proxy_or_upstream_error" if code >= 500
                  else "http_redirect_denied" if 300 <= code < 400
                  else "http_error")
        gateway_denial_shape = False
        if code == 403:
            try:
                gateway_denial_shape = json.loads(exc.read(4097)) == {"status": "denied"}
            except (ValueError, OSError):
                pass
        return {"reason": reason, "http_status": code, "gateway_denial_shape": gateway_denial_shape}
    except json.JSONDecodeError:
        return {"reason": "invalid_json_response", "http_status": 200}
    except (URLError, TimeoutError, OSError) as exc:
        cause = exc.reason if isinstance(exc, URLError) else exc
        reason = ("dns_failure" if isinstance(cause, socket.gaierror)
                  else "tls_failure" if isinstance(cause, ssl.SSLError)
                  else "connection_refused" if isinstance(cause, ConnectionRefusedError)
                  else "connection_reset" if isinstance(cause, ConnectionResetError)
                  else "timeout" if isinstance(cause, TimeoutError)
                  else "network_unreachable" if getattr(cause, "errno", None) in (errno.ENETUNREACH, errno.EHOSTUNREACH)
                  else "transport_error")
        return {"reason": reason, "http_status": None}
    except (ValueError, UnicodeError):
        return {"reason": "invalid_or_oversized_response", "http_status": None}
    return {"reason": "ready" if result == {"status": "ready"} else "unexpected_health_schema",
            "http_status": 200}


def provider_state(pod):
    if not isinstance(pod, dict):
        return {"status": "unobserved"}
    allowed = {"RUNNING", "INITIALIZING", "PROVISIONING", "STARTING", "STOPPED",
               "EXITED", "TERMINATED", "ERROR", "CREATED", "PENDING", "UNKNOWN"}
    row = {}
    for key in ("status", "desiredStatus", "runtimeStatus"):
        val = pod.get(key)
        row[key] = val.upper() if isinstance(val, str) and val.upper() in allowed else "UNKNOWN"
    row["runtime_reported"] = isinstance(pod.get("runtime"), dict)
    ports = pod.get("ports")
    row["http_port_declared"] = "8787/http" in ports if isinstance(ports, list) else None
    row["tcp_port_declared"] = "8787/tcp" in ports if isinstance(ports,list) else None
    return row


def startup_log_signals(pod_id, token, deadline):
    """Read exact provider SSE streams before teardown; never retain raw lines."""
    if not re.fullmatch(r"[A-Za-z0-9]{4,40}", pod_id):
        raise ValueError("exact Pod identity required")
    opener = build_opener(NoRedirect())
    reports = []
    for source in ("system", "container"):
        row = {"source": source, "http_status": None, "events": 0, "signals": []}
        remaining = (deadline - datetime.now(timezone.utc)).total_seconds()
        if remaining <= 1:
            row["error_type"] = "Deadline"
            reports.append(row)
            continue
        limit = monotonic() + min(8, remaining)
        request = Request(f"https://api.runpod.io/v2/pods/{pod_id}/logs?source={source}&tail=40",
                          headers={"Authorization": "Bearer " + token, "Accept": "text/event-stream"})
        try:
            with opener.open(request, timeout=min(5, remaining)) as response:
                row["http_status"] = response.status
                while monotonic() < limit and row["events"] < 40:
                    raw = response.readline(65537)
                    if not raw:
                        break
                    if len(raw) > 65536 or not raw.startswith(b"data:"):
                        continue
                    event = json.loads(raw[5:])
                    line = str(event.get("line", "")).lower()
                    row["events"] += 1
                    signals = {
                        "bootstrap_entered": ("anvil_gateway_event=bootstrap_entered",),
                        "env_validated": ("anvil_gateway_event=env_validated",),
                        "listener_bound": ("anvil_gateway_event=listener_bound",),
                        "bootstrap_failed": ("anvil_gateway_event=bootstrap_failed:",),
                        "image_pull": ("pulling image", "pull image", "image pull"),
                        "container_start": ("start container", "starting container"),
                        "entrypoint_error": ("executable file not found", "exec format error", "permission denied"),
                        "python_traceback": ("traceback (most recent call last)", "modulenotfounderror", "keyerror:"),
                        "oom": ("out of memory", "oomkilled"),
                        "port_bind_error": ("address already in use", "cannot assign requested address"),
                    }
                    for label, needles in signals.items():
                        if any(n in line for n in needles) and label not in row["signals"]:
                            row["signals"].append(label)
        except HTTPError as exc:
            row["http_status"] = exc.code
        except (URLError, OSError, ValueError, AttributeError) as exc:
            row["error_type"] = type(exc).__name__
        reports.append(row)
    return reports


class WorkerHealthFailure(TimeoutError):
    def __init__(self, observations, attempts, reason="worker_health_deadline"):
        super().__init__("exact worker never became healthy")
        self.diagnostic = {"stage": "worker_health", "reason": reason,
                           "exception": type(self).__name__, "attempts": attempts,
                           "observations": observations, "http_status": (
                               observations[-1]["health"]["http_status"] if observations else None)}
