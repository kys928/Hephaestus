"""Parallel public base acquisition; only the three pinned models may be published."""
import os,sys,json,time,hashlib,ssl,subprocess,re,shutil,tempfile
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from threading import Thread, Lock
from concurrent.futures import ThreadPoolExecutor
from hmac import compare_digest
from base64 import b64decode
M=json.loads(os.environ["ANVIL_STAGE_MANIFEST"])
ROLES=("controller","evaluator","judge")
TOTAL=32101346632
ROOT=Path("/workspace-global")
LOCAL=Path("/tmp/anvil-stage")
PREFIX=ROOT/"anvil-base-models-v1-8733d63099a99228"
TOKEN=os.environ["ANVIL_STAGE_TOKEN"]
REPORT={"status":"running","phase":"startup","expected_bytes":TOTAL,"target_mib_s":250,"verified_files":0,"published_bytes":0}
started=time.monotonic()
EMIT_LOCK=Lock()

def snapshot_report():
    doc=dict(REPORT)
    # File sizes are only observations: Xet can preallocate sparse files.
    observed=0
    try:
        for p in LOCAL.rglob("*"):
            if p.is_file() and (p.name.endswith(".incomplete") or p.name.endswith(".safetensors")):
                try:observed+=p.stat().st_size
                except FileNotFoundError:pass
    except OSError:pass
    doc["local_observed_file_bytes"]=observed
    doc["elapsed_seconds"]=round(time.monotonic()-started,2)
    return doc

def emit():
    doc=snapshot_report()
    doc["elapsed_seconds"]=round(time.monotonic()-started,2)
    with EMIT_LOCK:
        sys.stdout.write("ANVIL_CPU_STAGE_EVENT="+json.dumps(doc,sort_keys=True,separators=(",",":"))+"\n");sys.stdout.flush()

def progress():
    while True:
        emit()
        time.sleep(10)
def digest(path,expected):
    if path.is_symlink() or not path.is_file() or path.stat().st_size!=expected["bytes"]:raise ValueError("file length/type differs")
    h=hashlib.sha256()
    with path.open("rb") as f:
        while chunk:=f.read(8<<20):h.update(chunk)
    if h.hexdigest()!=expected["sha256"]:raise ValueError("file digest differs")
def snapshot(root,r):
    e=M[r]
    return root/("models--"+e["model_id"].replace("/","--"))/"snapshots"/e["revision"]
def index(path,r):
    files=M[r]["files"];mapping=json.loads((path/"model.safetensors.index.json").read_bytes())["weight_map"]
    observed={}
    for n in files:
        if not n.endswith(".safetensors"):continue
        with (path/n).open("rb") as f:
            size=int.from_bytes(f.read(8),"little")
            if not 0<size<100000000 or size+8>=files[n]["bytes"]:raise ValueError("invalid safetensors header")
            header=json.loads(f.read(size))
        for tensor,x in header.items():
            if tensor=="__metadata__":continue
            a,b=x["data_offsets"]
            if tensor in observed or not 0<=a<=b<=files[n]["bytes"]-size-8:raise ValueError("invalid tensor map")
            observed[tensor]=n
    if observed!=mapping:raise ValueError("weight index differs")
class Handler(BaseHTTPRequestHandler):
    def log_message(self,*a):pass
    def do_GET(self):
        if not compare_digest(self.headers.get("Authorization",""),"Bearer "+TOKEN):self.send_error(404);return
        if self.path=="/health":doc={"status":"ready"}
        elif self.path=="/report":
            doc=snapshot_report()
        else:self.send_error(404);return
        raw=json.dumps(doc,sort_keys=True).encode();self.send_response(200);self.send_header("Content-Type","application/json");self.send_header("Content-Length",str(len(raw)));self.end_headers();self.wfile.write(raw)
def run():
    assert set(M)==set(ROLES) and sum(x["bytes"] for e in M.values() for x in e["files"].values())==TOTAL
    if not ROOT.is_mount() or ROOT.is_symlink():raise RuntimeError("Global mount missing")
    if any(k in os.environ for k in ("RUNPOD_API_KEY","RUNPOD_S3_SECRET_ACCESS_KEY","HF_TOKEN","GITHUB_TOKEN")):raise PermissionError("control credential in worker")
    if sys.flags.isolated != 1 or json.loads(os.environ.get("ANVIL_ISOLATION_EVIDENCE","{}")).get("allowlist_reexec") is not True:raise PermissionError("isolated worker launch required")
    LOCAL.mkdir(mode=0o700,exist_ok=False)
    if shutil.disk_usage(LOCAL).free<TOTAL+8_000_000_000:raise RuntimeError("scratch insufficient")
    REPORT["phase"]="dependency_setup";emit()
    env=dict(os.environ,HF_XET_HIGH_PERFORMANCE="1",HF_HUB_DISABLE_TELEMETRY="1",HF_HUB_DISABLE_IMPLICIT_TOKEN="1",HF_HUB_DISABLE_PROGRESS_BARS="1",HF_HOME=str(LOCAL/"hf-home"),HF_XET_CHUNK_CACHE_SIZE_BYTES="0")
    os.environ.update({k:v for k,v in env.items() if k.startswith("HF_")})
    subprocess.run([sys.executable,"-I","-m","pip","--isolated","install","--disable-pip-version-check","--no-cache-dir","--only-binary=:all:","--index-url","https://pypi.org/simple","huggingface-hub==1.33.0","hf-xet==1.8.0"],check=True,timeout=240)
    from huggingface_hub import hf_hub_download
    from importlib.metadata import version
    REPORT["hf_xet_version"]=version("hf-xet")
    jobs=[]
    for r in ROLES:
        dest=snapshot(PREFIX,r);dest.mkdir(parents=True,exist_ok=True)
        for n,f in M[r]["files"].items():
            if Path(n).name!=n or not re.fullmatch(r"[A-Za-z0-9._-]+",n):raise ValueError("invalid model member")
            target=dest/n
            if target.exists():
                digest(target,f);REPORT["verified_files"]+=1;REPORT["published_bytes"]+=f["bytes"]
            else:jobs.append((r,n,f))
    REPORT["phase"]="parallel_download"
    begin=time.monotonic()
    def pull(item):
        r,n,f=item
        local=snapshot(LOCAL,r);local.mkdir(parents=True,exist_ok=True)
        downloaded=Path(hf_hub_download(repo_id=M[r]["model_id"],revision=M[r]["revision"],filename=n,local_dir=local,token=False))
        if downloaded!=local/n:raise RuntimeError("unexpected local path")
        digest(downloaded,f)
        return r,n,f,downloaded
    # Nine weight shards and small metadata run concurrently; native Xet also
    # parallelizes chunk retrieval. No separate benchmarking workload.
    from concurrent.futures import as_completed
    REPORT["downloaded_bytes"]=0
    REPORT["phase"]="parallel_download_and_publish";emit()
    # Object-backed Global: no rename, hard links or lock assumptions. One writer
    # per distinct final key; publish manifest only after every readback passes.
    def publish(item):
        r,n,f,p=item;target=snapshot(PREFIX,r)/n
        if target.exists():raise FileExistsError("unexpected existing target")
        with p.open("rb") as src,target.open("wb") as dst:
            shutil.copyfileobj(src,dst,8<<20)
        digest(target,f)
        return f["bytes"]
    with ThreadPoolExecutor(max_workers=12) as downloads, ThreadPoolExecutor(max_workers=6) as copies:
        pending=[]
        for future in as_completed([downloads.submit(pull,item) for item in jobs]):
            item=future.result()
            REPORT["downloaded_bytes"]+=item[2]["bytes"]
            REPORT["download_seconds"]=round(time.monotonic()-begin,3)
            REPORT["download_mib_s"]=round(REPORT["downloaded_bytes"]/max(.001,REPORT["download_seconds"])/1048576,2)
            pending.append(copies.submit(publish,item))
        for future in as_completed(pending):
            REPORT["published_bytes"]+=future.result();REPORT["verified_files"]+=1;emit()
    REPORT["phase"]="final_readback";emit()
    for r in ROLES:
        path=snapshot(PREFIX,r)
        for n,f in M[r]["files"].items():digest(path/n,f)
        index(path,r)
    receipt={"schema":"anvil.global-base-cache.v1","manifest_ref":"sha256:8733d63099a9922863416cf50ad612cc3c3fcafd63404dc8c931f4cf92a63885","roles":list(ROLES),"payload_bytes":TOTAL,"files":sum(len(e["files"]) for e in M.values()),"all_sha256_verified":True,"index_verified":True,"prefix":PREFIX.name}
    raw=json.dumps(receipt,sort_keys=True,separators=(",",":")).encode()
    marker=PREFIX/"CACHE_READY.json"
    if marker.exists():
        if marker.read_bytes()!=raw:raise RuntimeError("cache receipt differs")
    else:
        with marker.open("wb") as f:f.write(raw)
    if marker.read_bytes()!=raw:raise RuntimeError("receipt readback differs")
    REPORT.update(status="complete",phase="complete",receipt=receipt,receipt_sha256=hashlib.sha256(raw).hexdigest());emit()
def main():
    # Only public-model staging aggregates over the qualified direct TLS channel.
    # Token never grants file or command access.
    print("ANVIL_GATEWAY_EVENT=bootstrap_entered",flush=True)
    # Fail closed before any download if the qualified TLS listener cannot start.
    server=ThreadingHTTPServer(("0.0.0.0",8787),Handler)
    with tempfile.TemporaryDirectory(prefix="anvil-tls-") as directory:
        cert,key=Path(directory)/"cert.pem",Path(directory)/"key.pem"
        cert.write_bytes(b64decode(os.environ["ANVIL_TLS_CERT_B64"],validate=True))
        key.touch(mode=0o600);key.write_bytes(b64decode(os.environ["ANVIL_TLS_KEY_B64"],validate=True))
        context=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.minimum_version=ssl.TLSVersion.TLSv1_2
        context.load_cert_chain(cert,key)
        server.socket=context.wrap_socket(server.socket,server_side=True)
    del os.environ["ANVIL_TLS_KEY_B64"]
    Thread(target=server.serve_forever,daemon=True).start()
    print("ANVIL_GATEWAY_EVENT=listener_bound",flush=True)
    Thread(target=progress,daemon=True).start()
    try:run()
    except Exception as e:
        import traceback
        REPORT.update(status="failed",error_type=type(e).__name__,frames=[(Path(x.filename).name,x.lineno,x.name) for x in traceback.extract_tb(e.__traceback__)[-8:]]);emit()
    while True:time.sleep(5)
if __name__=="__main__":main()
