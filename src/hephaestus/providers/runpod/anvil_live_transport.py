"""Exact HTTPS worker transport; never retry an execution POST."""
from datetime import datetime, timezone, timedelta
from base64 import b64encode
import ipaddress
import ssl
import json
import re
from time import sleep, monotonic
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener, HTTPRedirectHandler, HTTPSHandler, ProxyHandler


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class WorkerOperationFailure(RuntimeError):
    def __init__(self,name,result):
        super().__init__("worker operation failed; no automatic retry")
        detail=result.get("detail")
        allowed_steps={"source_extract","dependency_lock","pip_install","pip_check","cuda_qualification","specialist_inference","environment_imports"}
        allowed_reasons={"archive_rejected","lock_mismatch","externally_managed_environment","disk_exhausted","dependency_hash_mismatch","dependency_unavailable",
                         "network_or_dns","tls_certificate","package_conflict","permission_denied","nonzero_exit",
                         "timeout","process_start_failed","output_ceiling","filesystem_failure","import_failure","effective_environment_mismatch",
                         "native_library","cuda_out_of_memory","cuda_runtime","generation_timeout","model_integrity","global_mount","replay_manifest_mismatch","replay_token_boundary","likelihood_replay_mismatch","grammar_mask_mismatch","actor_prompt_invalid","nccl_collective_timeout","cache_preflight_timeout","worker_signal_exit"}
        allowed_stages = {"environment_imports", "cuda_probe", "global_mount", "model_manifest", "diagnosis_adapter",
                          "diagnosis_load", "planner_adapter", "planner_load", "capsule_verification",
                          "specialist_inference"}
        allowed_stages.update({"model_staging","cooperative_round","evidence_retention"})
        allowed_stages.update("replay_"+role+"_"+part for role in ("judge","diagnosis","planner","controller","evaluator") for part in ("tokenizer","rows","manifest"))
        allowed_stages.update(role+"_"+part for role in ("diagnosis","planner") for part in ("sample","rollout","consensus","likelihood","optimizer","checkpoint"))
        allowed_stages.update({"acquired_cache_readback","cache_preflight_verified"})
        allowed_stages.update("acquired_"+role+"_verified" for role in ("controller","evaluator","judge"))
        allowed_exceptions = {"TypeError", "ValueError", "PermissionError", "FileNotFoundError", "OSError",
                              "RuntimeError", "KeyError", "ImportError", "ModuleNotFoundError", "TimeoutError",
                              "TimeoutExpired", "OutOfMemoryError", "ReadError", "BadZipFile",
                              "LocalEntryNotFoundError", "SafetensorError", "JSONDecodeError"}
        self.diagnostic={"stage":"worker_"+name,"reason":"worker_operation_failed","exception":"WorkerOperationFailure"}
        if isinstance(detail,dict) and detail.get("step") in allowed_steps and detail.get("reason") in allowed_reasons:
            self.diagnostic["worker_step"]=detail["step"]
            self.diagnostic["worker_reason"]=detail["reason"]
            rc=detail.get("returncode")
            if type(rc) is int and -255<=rc<=255:
                self.diagnostic["returncode"]=rc
            if detail.get("operation_stage") in allowed_stages:
                self.diagnostic["operation_stage"] = detail["operation_stage"]
            if detail.get("exception_type") in allowed_exceptions:
                self.diagnostic["worker_exception"] = detail["exception_type"]
            frames=detail.get("worker_frames")
            if isinstance(frames,list) and 0<len(frames)<=12 and all(isinstance(v,str) and re.fullmatch(r"[A-Za-z0-9_]{1,80}\.py:[0-9]{1,7}:[A-Za-z0-9_<>]{1,80}",v) for v in frames):
                self.diagnostic["worker_frames"]=frames
            mismatch=detail.get("replay_mismatch")
            if (isinstance(mismatch,dict) and set(mismatch)=={"role","expected","actual"}
                and mismatch["role"] in ("judge","diagnosis","planner","controller","evaluator")
                and all(isinstance(mismatch[k],str) and re.fullmatch(r"sha256:[0-9a-f]{64}",mismatch[k]) for k in ("expected","actual"))):
                self.diagnostic["replay_mismatch"]=mismatch
            row=detail.get("likelihood_mismatch")
            import math
            if (isinstance(row,dict) and set(row)=={"role","tokens","error","tolerance"} and row["role"] in ("diagnosis","planner")
                and type(row["tokens"]) is int and 1<=row["tokens"]<=384
                and type(row["tolerance"]) in (int,float) and row["tolerance"]==max(.1,.002*row["tokens"])
                and (row["error"] is None or (type(row["error"]) in (int,float) and math.isfinite(row["error"]) and row["error"]>row["tolerance"]))):
                self.diagnostic["likelihood_mismatch"]=row
            for key in ("stdout_bytes", "stderr_bytes", "worker_free_disk_bytes"):
                count = detail.get(key)
                if type(count) is int and 0 <= count < 2**63:
                    self.diagnostic[key] = count


class AnvilGatewayClient:
    def __init__(self, pod_id, token, deadline):
        if (not re.fullmatch(r"[A-Za-z0-9]{4,40}", pod_id)
                or not re.fullmatch(r"[a-f0-9]{64}", token) or deadline.tzinfo is None):
            raise ValueError("exact private worker transport identity required")
        self.base = f"https://{pod_id}-8787.proxy.runpod.net"
        self.token, self.deadline = token, deadline
        self.opener = build_opener(NoRedirect())

    def request(self, path, raw=None):
        remaining = (self.deadline - datetime.now(timezone.utc)).total_seconds()
        if remaining <= 0:
            raise TimeoutError("worker transport deadline expired")
        req = Request(self.base + path, data=raw, headers={
            "Authorization": "Bearer " + self.token, "Content-Type": "application/octet-stream",
        }, method="GET" if raw is None else "POST")
        socket_timeout = 3 if path.startswith("/telemetry/") else (10 if path == "/execute/setup" and raw == b"{}" else 90 if path == "/execute/setup" else 5 if path == "/result/setup" else 20)
        with self.opener.open(req, timeout=min(socket_timeout, remaining)) as response:
            body = response.read(2 * 1024 * 1024 + 1)
            if len(body) > 2 * 1024 * 1024:
                raise ValueError("worker result exceeds payload ceiling")
            return json.loads(body)

    def execute_setup(self, raw, *, deadline, no_progress_seconds=60):
        """One POST; bounded observation, not a retry or a heartbeat-based extension."""
        if deadline.tzinfo is None or not 0<no_progress_seconds<=60:
            raise ValueError("invalid setup time budget")
        original=self.deadline
        self.deadline=min(original,deadline,datetime.now(timezone.utc)+timedelta(seconds=300))
        last_progress=monotonic();last_stage=-1
        try:
            try:
                self.request("/execute/setup",raw)
            except HTTPError as exc:
                if exc.code!=409 and exc.code<500:raise
                print("CTDE_SETUP_POST_AMBIGUOUS=http_"+str(exc.code),flush=True)
            except (URLError,TimeoutError,OSError) as exc:
                print("CTDE_SETUP_POST_AMBIGUOUS="+type(exc).__name__,flush=True)
            while datetime.now(timezone.utc)<self.deadline:
                if monotonic()-last_progress>=no_progress_seconds:
                    raise TimeoutError("setup made no progress; terminate allocation")
                try:
                    result=self.request("/result/setup")
                except HTTPError as exc:
                    if exc.code<500:raise
                    sleep(1);continue
                except (URLError,TimeoutError,OSError):
                    sleep(1);continue
                if result.get("status")=="complete":return result["result"]
                if result.get("status")=="failed":raise WorkerOperationFailure("setup",result)
                if result.get("status") not in ("running","not_started"):
                    raise ValueError("unexpected setup status")
                progress=result.get("progress",0 if result["status"]=="running" else -1)
                if type(progress) is not int or not -1<=progress<=4 or progress<last_stage:
                    raise ValueError("invalid setup progress")
                if progress>last_stage:
                    last_stage=progress;last_progress=monotonic()
                    print("CTDE_SETUP_PROGRESS="+json.dumps({"phase":progress,"status":result["status"]}),flush=True)
                sleep(1)
            raise TimeoutError("five-minute startup deadline reached")
        finally:self.deadline=original

    def execute(self, name, raw):
        if name=="setup":return self.execute_setup(raw,deadline=self.deadline)
        if name not in {"setup", "qualify", "slot-0", "slot-1", "slot-2", "slot-3"}:
            raise ValueError("unknown bounded worker operation")
        try:
            self.request("/execute/" + name, raw)
        except HTTPError as exc:
            if exc.code != 409 and exc.code < 500:
                raise
        except (URLError, TimeoutError, OSError):
            # Ambiguous POST: observe, never POST again.
            pass
        while datetime.now(timezone.utc) < self.deadline:
            try:
                result = self.request("/result/" + name)
            except HTTPError as exc:
                if exc.code < 500:
                    raise
                sleep(3)
                continue
            except (URLError, TimeoutError, OSError):
                sleep(3)
                continue
            if result.get("status") == "complete":
                return result["result"]
            if result.get("status") == "failed":
                raise WorkerOperationFailure(name,result)
            if result.get("status") not in {"running", "not_started"}:
                raise ValueError("unrecognized bounded worker response")
            sleep(3)
        raise TimeoutError("worker result unresolved at deadline; no automatic retry")


def new_session_tls(deadline):
    """Ephemeral self-signed server certificate, trusted only by this controller."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID
    key=ec.generate_private_key(ec.SECP256R1())
    name=x509.Name([x509.NameAttribute(NameOID.COMMON_NAME,"anvil-session")])
    cert=(x509.CertificateBuilder().subject_name(name).issuer_name(name)
          .public_key(key.public_key()).serial_number(x509.random_serial_number())
          .not_valid_before(datetime.now(timezone.utc)-timedelta(minutes=2))
          .not_valid_after(deadline+timedelta(minutes=2))
          .add_extension(x509.BasicConstraints(ca=False,path_length=None),critical=True)
          .sign(key,hashes.SHA256()))
    pem=cert.public_bytes(serialization.Encoding.PEM)
    secret=key.private_bytes(serialization.Encoding.PEM,serialization.PrivateFormat.PKCS8,
                             serialization.NoEncryption())
    return pem, {"ANVIL_TLS_CERT_B64":b64encode(pem).decode(),"ANVIL_TLS_KEY_B64":b64encode(secret).decode()}


def direct_endpoint(pod):
    """Resolve the exact provider-reported v2 public TCP mapping, never guess."""
    runtime=pod.get("runtime")
    ports=runtime.get("ports") if isinstance(runtime,dict) else None
    if not isinstance(ports,list):
        raise ConnectionRefusedError("worker TCP mapping not ready")
    rows=[row for row in ports if isinstance(row,dict) and row.get("private")==8787 and row.get("type")=="tcp"]
    if len(rows)!=1:
        raise ConnectionRefusedError("exact worker TCP mapping not ready")
    row=rows[0]
    try:
        addr=ipaddress.ip_address(row.get("ip"))
    except ValueError:
        raise ConnectionRefusedError("worker public IP not ready") from None
    port=row.get("public")
    if not addr.is_global or type(port) is not int or not 1<=port<=65535:
        raise ConnectionRefusedError("worker public TCP endpoint not ready")
    host=f"[{addr}]" if addr.version==6 else str(addr)
    return f"https://{host}:{port}"


class DirectAnvilGatewayClient(AnvilGatewayClient):
    """TLS trust is limited to the exact ephemeral certificate; no proxy or redirect."""
    def __init__(self,pod_id,token,deadline,certificate,read_provider):
        super().__init__(pod_id,token,deadline)
        self.read_provider=read_provider
        context=ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        context.check_hostname=False  # peer identity is the unique session certificate, not the NAT IP
        context.verify_mode=ssl.CERT_REQUIRED
        context.minimum_version=ssl.TLSVersion.TLSv1_2
        context.load_verify_locations(cadata=certificate.decode("ascii"))
        self.opener=build_opener(ProxyHandler({}),HTTPSHandler(context=context),NoRedirect())
        self.base=None

    def request(self,path,raw=None):
        # Resolve before any operation, then freeze the endpoint after health.
        # The certificate remains the authority even if a public IP is reused.
        if self.base is None:
            base=direct_endpoint(self.read_provider())
            self.base=base
            try:
                result=super().request(path,raw)
            except Exception:
                self.base=None
                raise
            if path=="/health" and result!={"status":"ready"}:
                self.base=None
            return result
        return super().request(path,raw)
