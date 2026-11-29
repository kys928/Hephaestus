"""Exact base-image offline setup with actual TLS requests and no container network."""
from datetime import datetime,timedelta,timezone
from hashlib import sha256
import gzip
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from anvil_live_pod_gateway import make_setup_payload
from hephaestus.providers.runpod.anvil_live_transport import new_session_tls

ROOT=Path(__file__).resolve().parents[1]
IMAGE="runpod/pytorch@sha256:4d1721e62b56d345c83b4fd6090664be6daf9312caab5b2e76f23d8231941851"
LOCK_HASH="01dd1ff5af4241ac9b6f97f02009dcf21f30836fb3fa1687576eeece96d93c92"
RUNNER=r'''
from datetime import datetime,timezone
from hashlib import sha256
import json,os,ssl,subprocess,sys,time
from pathlib import Path
from threading import Thread
from urllib.request import Request,urlopen
from urllib.error import URLError,HTTPError
from anvil_live_pod_gateway import Gateway,command_executor,serve
# This container is a credential-free, network-disabled CPU fixture only.
# Capture full local pip failure output here, never in the deployed gateway.
_original_run=subprocess.run
def observe_run(args,*a,**kw):
    result=_original_run(args,*a,**kw)
    if isinstance(args,list) and args[1:3]==["-m","pip"]:
        print("ANVIL_CPU_PIP_ARGV="+json.dumps(args),flush=True)
        for label,data in (("STDOUT",result.stdout),("STDERR",result.stderr)):
            if data:
                print("ANVIL_CPU_PIP_"+label+"="+data.decode("utf-8","replace")[-20000:],flush=True)
        print("ANVIL_CPU_PIP_RETURN="+str(result.returncode),flush=True)
    return result
subprocess.run=observe_run
fixture=Path("/fixture")
manifest=json.loads((fixture/"manifest.json").read_bytes())
os.environ.update(manifest["tls_env"])
deadline=datetime.fromisoformat(manifest["deadline"])
root=Path("/tmp/anvil-offline-exact")
raw=(fixture/"setup.zip").read_bytes()
token="a"*64
g=Gateway(root,token,deadline,command_executor(root,deadline,
          manifest["source_sha256"],manifest["lock_sha256"],manifest["payload_sha256"]))
t=Thread(target=serve,args=(g,),daemon=True);t.start()
context=ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
context.check_hostname=False
context.load_verify_locations(cafile=str(fixture/"certificate.pem"))
def request(path,raw=None,auth=token):
    req=Request("https://127.0.0.1:8787"+path,data=raw,
                headers={"Authorization":"Bearer "+auth,"Content-Type":"application/octet-stream"})
    try:
        with urlopen(req,context=context,timeout=30) as resp:
            return resp.status,json.load(resp)
    except HTTPError as exc:
        return exc.code,json.load(exc)
try:
    for _ in range(50):
        try:
            if request("/health")== (200,{"status":"ready"}): break
        except (URLError,OSError):pass
        time.sleep(.1)
    else: raise RuntimeError("TLS readiness failed")
    assert request("/health",auth="b"*64)[0]==403
    assert request("/execute/qualify",b"{}")[0]==400
    assert request("/execute/setup",raw)==(202,{"status":"consumed"})
    assert request("/execute/setup",raw)==(409,{"status":"consumed"})
    while datetime.now(timezone.utc)<deadline:
        status,doc=request("/result/setup")
        assert status==200
        if doc["status"]=="failed":
            print("ANVIL_CPU_SETUP_FAILURE="+json.dumps(doc,sort_keys=True),flush=True)
            raise RuntimeError("offline setup failed")
        if doc["status"]=="complete":
            assert doc["result"]=={"source_sha256":manifest["source_sha256"],"lock_sha256":manifest["lock_sha256"],
                                  "setup_payload_sha256":manifest["payload_sha256"]}
            break
        assert doc["status"]=="running"
        time.sleep(2)
    else: raise TimeoutError("offline setup deadline")
    subprocess.run([sys.executable,str(root/"source/scripts/anvil_effective_environment.py"),
                    str(root/"source/requirements-anvil-live.lock"),str(root/"effective.json")],check=True)
    actual=json.loads((root/"effective.json").read_bytes())
    expected=json.loads((fixture/"expected.json").read_bytes())
    if actual!=expected:
        diffs={k:{"expected":expected["packages"].get(k),"actual":actual["packages"].get(k)}
               for k in sorted(set(expected["packages"])|set(actual["packages"]))
               if expected["packages"].get(k)!=actual["packages"].get(k)}
        print("ANVIL_CPU_ENVIRONMENT_DIFF="+json.dumps(diffs,sort_keys=True),flush=True)
        raise RuntimeError("effective environment differs from certified CPU receipt")
    print("ANVIL_EXACT_IMAGE_OFFLINE_SETUP_QUALIFIED=true",flush=True)
finally:
    g.deadline=datetime.now(timezone.utc)
    t.join(3)
'''
def main():
    lock=(ROOT/"requirements-anvil-live.lock").read_bytes()
    assert sha256(lock).hexdigest()==LOCK_HASH
    source=gzip.compress(subprocess.check_output(["git","archive","--format=tar","HEAD","src","scripts","configs/models",
        "docs/evidence/role-model-stack-v1/certification.json","requirements-anvil-live.lock"],cwd=ROOT),mtime=0)
    wheelhouse=Path(sys.argv[1])
    payload=make_setup_payload(source,wheelhouse,lock)
    print("ANVIL_OFFLINE_PAYLOAD_BYTES="+str(len(payload)),flush=True)
    with TemporaryDirectory(prefix="anvil-offline-fixture-") as directory:
        root=Path(directory)
        deadline=datetime.now(timezone.utc)+timedelta(minutes=12)
        cert,tls_env=new_session_tls(deadline)
        (root/"manifest.json").write_text(json.dumps({"deadline":deadline.isoformat(),"tls_env":tls_env,
            "source_sha256":sha256(source).hexdigest(),"lock_sha256":LOCK_HASH,"payload_sha256":sha256(payload).hexdigest()}))
        (root/"certificate.pem").write_bytes(cert)
        (root/"setup.zip").write_bytes(payload)
        (root/"check.py").write_text(RUNNER)
        shutil.copyfile(ROOT/"scripts/anvil_live_pod_gateway.py",root/"anvil_live_pod_gateway.py")
        shutil.copyfile(ROOT/"configs/research/anvil_runtime_image_qualification.json",root/"expected.json")
        subprocess.run(["docker","run","--rm","--network","none","--entrypoint","python",
                        "-v",str(root)+":/fixture:ro",IMAGE,"/fixture/check.py"],check=True,cwd=ROOT)
if __name__=="__main__":
    main()
