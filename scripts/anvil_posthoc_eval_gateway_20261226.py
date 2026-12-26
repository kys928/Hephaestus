"""Fixed inference-only HTTPS gateway. No provider API or training.
Deployment must supply a source-hashed bundle; this is not a paid release."""
import base64, json, os, re, ssl, threading, subprocess, sys
from pathlib import Path
from datetime import datetime,timezone
from hashlib import sha256
from hmac import compare_digest
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer

BASE=Path("/opt/anvil-runtime")
ROOT=Path("/workspace/anvil-posthoc-eval")
SOURCE="0cac5f6c272a06f4f5a4872507c9bee287ff4cf6"
BUNDLE_FILES={"anvil_posthoc_eval_entry_20261226.py","anvil_posthoc_eval_20261226.py","anvil_posthoc_eval_worker_20261226.py","anvil_posthoc_split_worker_20261226.py","anvil_landlock_staging_20261226.py","anvil_landlock_base_stage_20261226.py"}
MAX=32*1024*1024

def bundle_from_env(env,expected):
    raw=base64.b64decode(env["ANVIL_EVAL_BUNDLE"],validate=True)
    if sha256(raw).hexdigest()!=expected:raise PermissionError("worker bundle changed")
    files=json.loads(raw)
    if set(files)!=BUNDLE_FILES or not all(isinstance(v,str) for v in files.values()):
        raise PermissionError("worker bundle roster differs")
    if len(raw)>100000:raise PermissionError("oversized worker bundle")
    return files

def mount_command(entry,root,deadline):
    # No interpolation of dynamic shell commands: paths/deadline are passed
    # positionally into a constant shell. Only a private bind remount, no
    # change to underlying Global volume or its files.
    return ["unshare","--mount","--propagation","private","/bin/bash","-ceu",
      'mount --bind /workspace-global /workspace-global; mount -o remount,bind,ro /workspace-global; exec "$@"',
      "anvil-eval",sys.executable,"-u",str(entry),"--root",str(root),"--deadline",deadline.isoformat()]

def child_env(env):
    keys=("PATH","HOME","LANG","LC_ALL","LD_LIBRARY_PATH","CUDA_HOME","CUDA_PATH","CUDA_VISIBLE_DEVICES","NVIDIA_VISIBLE_DEVICES","NVIDIA_DRIVER_CAPABILITIES","RUNPOD_POD_ID")
    return {**{k:env[k] for k in keys if k in env},"PYTHONPATH":"/opt/anvil-runtime/source/src:/opt/anvil-runtime/source/scripts:/opt/anvil-runtime/overlay",
      "HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1","PYTHONDONTWRITEBYTECODE":"1","PYTHONNOUSERSITE":"1"}

CUDA_STEPS={"torch_import","torch_version","compiled_cuda","cuda_device_count","cuda_is_available","cuda_bf16","cuda_device_properties","gpu_name","gpu_memory","gpu_compute_capability","cuda_scalar_allocate","cuda_scalar_sync","cuda_scalar_readback","cuda_scalar_cleanup"}
CUDA_OBSERVATIONS={"torch_version","compiled_cuda","logical_devices","cuda_available","bf16_supported","name","total_memory","compute_capability"}
CUDA_HINTS={"permission denied","operation not permitted","no cuda gpus","cuda driver","driver version","cuda initialization","not supported","libcuda","nvidia-uvm","device count"}
def validate_cuda_diagnostic(diag):
    if not isinstance(diag,dict) or set(diag)!={"step","exception","errno","path","observed","hints"} or diag["step"] not in CUDA_STEPS or not isinstance(diag["exception"],str) or not re.fullmatch(r"[A-Za-z_]{1,60}",diag["exception"]):
        raise PermissionError("invalid CUDA diagnostic")
    if diag["errno"] is not None and type(diag["errno"]) is not int:raise PermissionError("invalid CUDA errno")
    if diag["path"] is not None and (not isinstance(diag["path"],str) or not re.fullmatch(r"/dev/(?:nvidia[0-9]+|nvidiactl|nvidia-uvm|nvidia-uvm-tools|nvidia-modeset|nvidia-caps/nvidia-cap[0-9]+)",diag["path"])):raise PermissionError("invalid CUDA path")
    o=diag["observed"]
    if not isinstance(o,dict) or set(o)-CUDA_OBSERVATIONS:raise PermissionError("invalid CUDA observations")
    for v in o.values():
        if v is None or type(v) in (int,bool):continue
        if isinstance(v,str) and len(v)<=128 and (v=="<unreported>" or re.fullmatch(r"[A-Za-z0-9 .()+_-]+",v)):continue
        if isinstance(v,list) and len(v)==2 and all(type(x) is int for x in v):continue
        raise PermissionError("invalid CUDA observation value")
    if not isinstance(diag["hints"],list) or any(x not in CUDA_HINTS for x in diag["hints"]):raise PermissionError("invalid CUDA hints")
    return diag

def validate_worker_exception_detail(diag):
    safe_files={"anvil_posthoc_eval_entry_20261226.py","anvil_posthoc_split_worker_20261226.py","anvil_posthoc_eval_worker_20261226.py","anvil_landlock_staging_20261226.py","anvil_landlock_base_stage_20261226.py","anvil_ctde_sequential.py","anvil_sequential.py","original_cuda_identity.py","global_volume.py","anvil_ctde_actor.py"}
    if set(diag)!={"exception","code","errno","frames"} or not re.fullmatch(r"[A-Za-z_]{1,60}",diag["exception"]) or diag["code"] not in (None,"unsupported_operand_types","missing_required_argument","unexpected_keyword") or diag["errno"] is not None and type(diag["errno"]) is not int or not isinstance(diag["frames"],list) or len(diag["frames"])>8:raise PermissionError("worker exception diagnostic differs")
    for f in diag["frames"]:
        if set(f)!={"file","line","function"} or f["file"] not in safe_files or type(f["line"]) is not int or f["line"]<=0 or not re.fullmatch(r"[A-Za-z_<>][A-Za-z0-9_<>]{0,80}",f["function"]):raise PermissionError("worker exception frame differs")
    return diag

class Gateway:
    def __init__(self,deadline,files,*,root=ROOT,popen=subprocess.Popen):
        if deadline.tzinfo is None or not 0<(deadline-datetime.now(timezone.utc)).total_seconds()<=3600:raise PermissionError("lease outside bound")
        self.deadline=deadline;self.root=root;self.popen=popen;self.lock=threading.Lock()
        self.state="ready";self.rows=[];self.failure=None;self.result=None;self.stage="gateway_ready";self.adapter_failure=None;self.cuda_diagnostic=None;self.worker_exception_detail=None;self.stage_evidence=[]
        root.mkdir(mode=0o700,parents=True,exist_ok=False)
        # Keep script path separate from model scratch; ROOT calculation of
        # worker is pinned runtime source unless scripts are written there.
        self.scripts=BASE/"source/scripts"
        for name,src in files.items():
            with (self.scripts/name).open("x") as f:f.write(src)

    def start(self):
        with self.lock:
            if self.state!="ready" or datetime.now(timezone.utc)>=self.deadline:return False
            self.state="running"
            threading.Thread(target=self._run,daemon=True).start()
            return True

    def _run(self):
        proc=None
        try:
            proc=self.popen([sys.executable,"-u",str(self.scripts/"anvil_posthoc_eval_entry_20261226.py"),"--root",str(self.root),"--deadline",self.deadline.isoformat()],
                env=child_env(os.environ),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,start_new_session=True)
            for raw in proc.stdout:
                if len(raw)>MAX:raise ValueError("worker output limit")
                line=raw.decode("utf-8",errors="replace").strip()
                with self.lock:
                    if line.startswith("ANVIL_EVAL_STAGE="):
                        stage=line.split("=",1)[1]
                        if stage in ("inference_handoff_start","inference_handoff_verified","inference_child_inputs_verified","mount_verified","cuda_probe","base_stage","trained_stage","adapter_stage","stage_receipt","stage_receipt_written","stage_child_exit","inference_child_start","inference_guard_start","inference_guard_installed","inference_preflight_guard_start","inference_preflight_guard_installed","inference_preflight_cuda","frozen_actor_setup","paired_rollout","retention") or re.fullmatch(r"adapter_(judge|diagnosis|planner|controller|evaluator)_(open|copy|verified)",stage):self.stage=stage
                    elif line.startswith("ANVIL_EVAL_EXCEPTION="):
                        kind=line.split("=",1)[1]
                        if re.fullmatch(r"[A-Za-z_]{1,60}",kind) and self.failure is None:self.failure=kind
                    elif line.startswith("ANVIL_EVAL_WORKER_EXCEPTION_DETAIL="):
                        diag=json.loads(line.split("=",1)[1])
                        validate_worker_exception_detail(diag)
                        if self.worker_exception_detail is None:self.worker_exception_detail=diag
                    elif line.startswith("ANVIL_EVAL_CUDA_DIAGNOSTIC="):
                        diag=json.loads(line.split("=",1)[1])
                        validate_cuda_diagnostic(diag)
                        if self.cuda_diagnostic is None:self.cuda_diagnostic=diag
                    elif line.startswith("ANVIL_EVAL_ADAPTER_FAILURE="):
                        diag=json.loads(line.split("=",1)[1])
                        allowed={"role","step","exception","errno","detail","archive_sha256","expected_bytes"}
                        if set(diag)!=allowed or diag["role"] not in ("judge","diagnosis","planner","controller","evaluator") or diag["step"] not in ("archive_open","archive_copy") or not re.fullmatch(r"[A-Za-z_]{1,60}",diag["exception"]) or not re.fullmatch(r"[a-f0-9]{64}",diag["archive_sha256"]) or type(diag["expected_bytes"]) is not int or diag["expected_bytes"]<=0 or (diag["errno"] is not None and type(diag["errno"]) is not int) or (diag["detail"] is not None and not re.fullmatch(r"adapter_[a-z0-9_]{1,60}",diag["detail"])):
                            raise PermissionError("invalid adapter diagnostic")
                        self.adapter_failure=diag
                    elif line.startswith("ANVIL_EVAL_STAGE_EVIDENCE="):
                        evidence=json.loads(line.split("=",1)[1])
                        if set(evidence)!={"phase","bytes","files","seconds","receipt_ref"} or evidence["phase"] not in ("early_cuda_admission","inference_handoff","adapter_stage","base_stage","trained_stage") or not re.fullmatch(r"sha256:[a-f0-9]{64}",evidence["receipt_ref"]) or type(evidence["bytes"]) is not int or type(evidence["files"]) is not int or not isinstance(evidence["seconds"],(float,int)) or len(self.stage_evidence)>=5:
                            raise PermissionError("invalid stage evidence")
                        self.stage_evidence.append(evidence)
                    elif line.startswith("unshare:") and "Operation not permitted" in line:
                        self.failure="mount_namespace_permission_denied"
                    elif line.startswith("mount:") and ("permission denied" in line.lower() or "operation not permitted" in line.lower()):
                        self.failure="read_only_bind_permission_denied"
                    elif line.startswith("ANVIL_EVAL_ROW="):
                        name=line.split("=",1)[1]
                        if not re.fullmatch(r"[a-f0-9]{64}\.json",name) or name in self.rows:raise PermissionError("row receipt invalid")
                        self.rows.append(name)
                    elif line.startswith("ANVIL_EVAL_RESULT="):
                        value=line.split("=",1)[1]
                        if not re.fullmatch(r"[a-f0-9]{64}",value):raise PermissionError("result receipt invalid")
                        self.result=value
            code=proc.wait(timeout=15)
            with self.lock:
                self.state="complete" if code==0 and len(self.rows)==2 and self.result else "failed"
                if self.state=="failed" and self.failure is None:self.failure="worker_exit_"+str(code)
        except Exception as e:
            with self.lock:self.state="failed";self.failure=type(e).__name__
        finally:
            if proc is not None and proc.poll() is None:proc.kill()

    def status(self):
        with self.lock:return {"pod_id":os.environ.get("RUNPOD_POD_ID"),"state":self.state,"rows":list(self.rows),"result":self.result,"failure":self.failure,"stage":self.stage,"adapter_failure":self.adapter_failure,"cuda_diagnostic":self.cuda_diagnostic,"worker_exception_detail":self.worker_exception_detail,"stage_evidence":list(self.stage_evidence)}

    def artifact(self,name):
        with self.lock:
            if name not in self.rows and not(name=="result.json" and self.state=="complete"):
                raise PermissionError("artifact unavailable")
        p=self.root/"evidence"/name
        if p.is_symlink() or not p.is_file() or p.stat().st_size>MAX:raise PermissionError("artifact invalid")
        data=p.read_bytes()
        if sha256(data).hexdigest()!=self.result and name=="result.json":raise PermissionError("result digest differs")
        return data

def handler(gateway,token):
    class H(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def send_json(self,status,doc):self.send_raw(status,json.dumps(doc,separators=(",",":")).encode())
        def send_raw(self,status,raw):
            self.send_response(status);self.send_header("Content-Type","application/json");self.send_header("Content-Length",str(len(raw)));self.end_headers();self.wfile.write(raw)
        def auth(self):
            if compare_digest(self.headers.get("Authorization",""),"Bearer "+token):return True
            self.send_json(401,{"error":"unauthorized"});return False
        def do_GET(self):
            if not self.auth():return
            if self.path=="/status":self.send_json(200,gateway.status())
            elif self.path.startswith("/artifact/"):
                try:self.send_raw(200,gateway.artifact(self.path.removeprefix("/artifact/")))
                except PermissionError:self.send_json(409,{"error":"not_available"})
            else:self.send_json(404,{"error":"not_found"})
        def do_POST(self):
            if not self.auth():return
            if self.path!="/start" or self.headers.get("Content-Length","0")!="0":self.send_json(400,{"error":"invalid"});return
            accepted=gateway.start();self.send_json(202 if accepted else 409,{"accepted":accepted})
    return H

def main():
    raw=(BASE/"runtime.json").read_bytes()
    doc=json.loads(raw)
    canonical=json.dumps(doc,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()
    if sha256(canonical).hexdigest()!="83d3bb48012c41aac3b22612858e8f570e59a127d50545ce4c229922ebd37315" or doc["source_commit"]!=SOURCE:
        raise PermissionError("baked runtime identity differs")
    if os.environ.get("ANVIL_EVAL_REGION")=="EU-CZ-1":raise PermissionError("excluded region")
    deadline=datetime.fromisoformat(os.environ["ANVIL_EVAL_DEADLINE"])
    files=bundle_from_env(os.environ,os.environ["ANVIL_EVAL_BUNDLE_SHA256"])
    token=os.environ["ANVIL_EVAL_TOKEN"]
    if re.fullmatch(r"[a-f0-9]{64}",token) is None:raise PermissionError("invalid private bearer")
    gateway=Gateway(deadline,files)
    cert=ROOT/"cert.pem";key=ROOT/"key.pem"
    for p,k in ((cert,"ANVIL_TLS_CERT_B64"),(key,"ANVIL_TLS_KEY_B64")):
        fd=os.open(p,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        with os.fdopen(fd,"wb") as stream:stream.write(base64.b64decode(os.environ[k],validate=True))
    server=ThreadingHTTPServer(("0.0.0.0",8787),handler(gateway,token))
    ctx=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER);ctx.load_cert_chain(cert,key)
    server.socket=ctx.wrap_socket(server.socket,server_side=True)
    server.timeout=1
    while datetime.now(timezone.utc)<deadline:server.handle_request()
    server.server_close()

if __name__=="__main__":main()
