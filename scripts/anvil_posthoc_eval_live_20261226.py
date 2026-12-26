"""Locked live inference entry. Inactive until exact independent CPU/image gates
and owner activation are committed. No paid workflow installed by this file."""
from datetime import datetime,timezone,timedelta
from pathlib import Path
import json,os,sys,subprocess,tempfile,time
from urllib.request import Request,urlopen
from hephaestus.infrastructure.secrets import EnvironmentSecretsProvider
from hephaestus.providers.runpod.execution import RunPodExecutionAdapter
from hephaestus.providers.runpod.storage import RunPodNetworkVolumeStorage
from hephaestus.providers.runpod.anvil_live_retention import AnvilRetainedWriter
from hephaestus.providers.runpod.cost_intelligence import ReadOnlyRunPodPricing
from anvil_posthoc_eval_provider_20261226 import EvalIdentity,BoundProvider,EvalTransport,config,GLOBAL,SKU
from anvil_posthoc_eval_broker_20261226 import Broker,active_job,now
from anvil_posthoc_eval_controller_20261226 import run_controller,run_watchdog
from anvil_posthoc_eval_admission_20261226 import PLAN_REF,ref
ROOT=Path(__file__).resolve().parents[1]
APPROVAL="configs/research/anvil_posthoc_eval_activation_20261226.json"
WORKFLOW=".github/workflows/anvil-posthoc-live-20261226.yml"
BRANCH="repair/anvil-split-adapter-diagnostic-20261226"
ALLOC=ref({"plan_ref":PLAN_REF,"mission":"landlock-early-cuda-adapter-first-v2","authorized_date":"2026-12-26","max_pods":1,"cap":"2.80","lease_seconds":3600})
def get(route):
    req=Request("https://api.github.com/repos/kys928/Hephaestus"+route,headers={"Authorization":"Bearer "+os.environ["GITHUB_TOKEN"],"Accept":"application/vnd.github+json"})
    with urlopen(req,timeout=10) as r:return json.load(r)
def qualify(doc):
    head=os.environ["GITHUB_SHA"]
    if os.environ.get("GITHUB_RUN_ATTEMPT")!="1" or os.environ.get("GITHUB_REF_NAME")!=BRANCH or doc["authorized"] is not True:
        raise PermissionError("activation invalid")
    if doc["allocation_ref"]!=ALLOC or doc["plan_ref"]!=PLAN_REF or doc["region"]=="EU-CZ-1":
        raise PermissionError("scope changed")
    if subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()!=head:
        raise PermissionError("checkout differs")
    qualified=doc["qualified_source"]
    changed=set(subprocess.check_output(["git","diff","--name-status",qualified,head],cwd=ROOT,text=True).splitlines())
    if changed!={"A\t"+APPROVAL,"A\t"+WORKFLOW}:
        raise PermissionError("activation added unqualified files")
    if (ROOT/WORKFLOW).read_bytes()!=(ROOT/"docs/operations/anvil-posthoc-live-20261226.yml").read_bytes():
        raise PermissionError("active workflow differs from qualified template")
    for kind,workflow,job in (("cpu",".github/workflows/anvil-posthoc-cpu-preflight-20261226.yml","frozen-evaluation-fixture"),
                              ("image",".github/workflows/anvil-posthoc-image-preflight-20261226.yml","exact-image-cpu-import")):
        rid=doc[kind+"_run_id"]
        row=get("/actions/runs/"+str(rid))
        if row["head_sha"]!=qualified or row["head_branch"]!=BRANCH or row["path"]!=workflow or row["conclusion"]!="success" or row["run_attempt"]!=1:
            raise PermissionError("exact qualified job missing: "+kind)
        js=get("/actions/runs/"+str(rid)+"/jobs")["jobs"]
        if len(js)!=1 or js[0]["name"]!=job or js[0]["conclusion"]!="success":raise PermissionError("missing exact job")
    return doc
def main(mode):
    doc=qualify(json.loads((ROOT/APPROVAL).read_bytes()))
    identity=EvalIdentity(os.environ["GITHUB_SHA"])
    cfg=config();secrets=EnvironmentSecretsProvider()
    with tempfile.TemporaryDirectory(prefix="anvil-posthoc-"+mode+"-") as root:
        disk=RunPodNetworkVolumeStorage.from_boto3(cfg,secrets);disk.head_volume()
        provider=RunPodExecutionAdapter(cfg,secrets,state_root=Path(root)/"provider")
        box=AnvilRetainedWriter(disk.client,"cviwpryzao",identity.marker)
        bound=BoundProvider(provider,identity,ReadOnlyRunPodPricing(bearer_token=os.environ["RUNPOD_API_KEY"]),box)
        broker=Broker(box,root,bound,mode=mode)
        if mode=="watchdog":
            start=now();hard=start+timedelta(seconds=3600)
            if bound.discover_exact(identity.operation_id) or box.allocation_intent(ALLOC) is not None:
                raise PermissionError("prior or consumed evaluation allocation")
            broker.box.publish_message("ready",{"started":start.isoformat(),"job_id":str(active_job("watchdog")["id"])})
            while now()<start+timedelta(minutes=5):
                scope=broker.read("scope")
                if scope is not None:
                    if scope["operation_id"]!=identity.operation_id or scope["allocation_ref"]!=ALLOC or scope["plan_ref"]!=PLAN_REF or scope["region"]!=doc["region"] or datetime.fromisoformat(scope["start"])!=start or datetime.fromisoformat(scope["hard_deadline"])!=hard:
                        raise PermissionError("watchdog scope mismatch")
                    review=run_watchdog(scope,broker=broker,provider=bound)
                    print("ANVIL_POSTHOC_REVIEW="+json.dumps(review),flush=True)
                    if review["independent_cleanup_confirmed"] is not True:raise SystemExit(1)
                    return
                time.sleep(3)
            raise TimeoutError("no controller scope; no allocation authorized")
        if mode!="controller":raise PermissionError("invalid mode")
        deadline=now()+timedelta(minutes=5)
        while now()<deadline:
            ready=broker.read("ready")
            if ready is not None:break
            time.sleep(3)
        else:raise TimeoutError("watchdog not ready")
        j=active_job("watchdog")
        if ready["job_id"]!=str(j["id"]):raise PermissionError("watchdog identity differs")
        start=datetime.fromisoformat(ready["started"]);hard=start+timedelta(seconds=3600)
        scope={"operation_id":identity.operation_id,"allocation_ref":ALLOC,"plan_ref":PLAN_REF,"global_volume":GLOBAL,"gpu":SKU,
            "region":doc["region"],"training":False,"promotion":False,"max_allocations":1,
            "start":start.isoformat(),"hard_deadline":hard.isoformat(),"work_deadline":(hard-timedelta(seconds=360)).isoformat(),
            "controller_run_id":str(active_job("controller")["id"])}
        if now()-start>timedelta(minutes=5):raise PermissionError("insufficient active watchdog lease")
        bound.prepare(scope)
        result=run_controller(scope,broker=broker,provider=bound,transport=EvalTransport(bound))
        print("ANVIL_POSTHOC_TERMINAL="+json.dumps(result),flush=True)
        if result["failure"]:raise SystemExit(1)
if __name__=="__main__":main(sys.argv[1])
