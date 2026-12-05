"""One approved high-throughput CPU staging Pod, with independent lifetime fence."""
import os,json,time,re
from pathlib import Path
from datetime import datetime,timezone,timedelta
from decimal import Decimal
from secrets import token_hex
from hashlib import sha256
from tempfile import TemporaryDirectory
import anvil_global_audit_control as audit
from anvil_ctde_sequential_control import provider_for,mailbox
from hephaestus.providers.runpod.anvil_live_lease import AnvilPodIdentity,GLOBAL
from hephaestus.providers.runpod.global_volume import GlobalVolumeConfig
from hephaestus.providers.runpod.cost_intelligence import ReadOnlyRunPodPricing,usd
from hephaestus.providers.runpod.anvil_live_transport import AnvilGatewayClient
from hephaestus.providers.runpod.anvil_live_startup import gateway_launch
from hephaestus.schemas.anvil_ctde import digest
from hephaestus.storage.verified import canonical_bytes
ROOT=Path(__file__).resolve().parents[1]
LEASE=3600
MAX_RATE=Decimal("1.00")
DISK=80
DISK_COST=Decimal(".02")
BASE="hephaestus-cpu-stage"
# Single source of truth for the exact accepted Global-only storage shape.
MOUNTS=GlobalVolumeConfig(GLOBAL).mounts()
SCOPE={"schema":"anvil.cpu-base-stage.v1","campaign":"20261205-czech-03","max_usd":"1.00","seconds":LEASE,"disk":DISK,"max_pods":1,"max_base_bytes":32101346632,"target_mib_s":250,"region":"EU-CZ-1","cpu":"cpu3c","vcpus":16}
PLAN=digest(SCOPE)
def now():return datetime.now(timezone.utc)
class Identity(AnvilPodIdentity):
    @property
    def name(self):return BASE+"-"+self.operation_id[:32]
def select(provider):
    q=ReadOnlyRunPodPricing(bearer_token=os.environ["RUNPOD_API_KEY"])
    base="https://api.runpod.io/v2"
    assert q._request(base+"/global-volumes/"+GLOBAL,"GET",None)["id"]==GLOBAL
    status,raw=provider._request("GET","catalog/cpus?include=AVAILABILITY&product=POD")
    if status!=200:raise RuntimeError("CPU catalog unavailable")
    cpus=raw.get("cpus",[]) if isinstance(raw,dict) else raw
    print("CPU_STAGE_CATALOG="+json.dumps(cpus,sort_keys=True)[:18000],flush=True)
    choices=[]
    for c in cpus:
        price=usd(c.get("price",{}).get("securePerVcpu",0))
        if price<=0 or c["id"]!="cpu3c":continue
        lo=c.get("vcpu",{}).get("min",c.get("minVcpu",2));hi=c.get("vcpu",{}).get("max",c.get("maxVcpu",0))
        if not hi:continue
        for n in (16,):
            rate=price*n+DISK_COST
            if not lo<=n<=hi or rate>MAX_RATE or c.get("maxContainerDiskGbPerVcpu",c.get("diskLimitPerVcpu",0))*n<DISK:continue
            for dc in c.get("dataCenters",[]):
                region=dc.get("id") if isinstance(dc,dict) else dc
                if region!="EU-CZ-1":continue
                stock=dc.get("availability","LOW") if isinstance(dc,dict) else "LOW"
                if stock not in ("HIGH","MEDIUM","LOW","AVAILABLE"):continue
                choices.append({"sku":c["id"],"vcpus":n,"region":region,"rate":str(rate),"stock":stock,"ram":float(c.get("ramGbPerVcpu",c.get("ramMultiplier",0)))*n})
    account=q.account()
    if account.autopay_enabled:raise PermissionError("unexpected autopay")
    print("CPU_STAGE_CANDIDATES="+json.dumps({"before_funding":len(choices),"autopay":account.autopay_enabled,"max_vcpus":max((c["vcpus"] for c in choices),default=0)}),flush=True)
    choices=[c for c in choices if account.credit_balance_usd>=Decimal(c["rate"])+account.already_spending_usd_per_hour+Decimal(".05")]
    if not choices:raise RuntimeError("no fundable CPU configuration")
    choices.sort(key=lambda c:(-c["vcpus"],-c["ram"],{"HIGH":0,"AVAILABLE":1,"MEDIUM":2,"LOW":3}[c["stock"]],Decimal(c["rate"]),{"EU-NL-1":0,"EU-RO-1":1,"EU-CZ-1":2}.get(c["region"],3),c["region"]))
    return choices[0]
def check(identity,pod,s):
    identity.owned(pod)
    cpu=pod.get("cpu") or {}
    fields={"cpu_sku":cpu.get("id")==s["sku"],"vcpus":cpu.get("vcpuCount")==s["vcpus"],"cpu_only":not pod.get("gpu"),"region":pod.get("dataCenterId")==s["region"],"mounts":pod.get("mounts")==MOUNTS,"disk":pod.get("disk")==DISK,"price":0<usd(pod.get("costPerHr",pod.get("cost")))<=Decimal(s["rate"])-DISK_COST}
    failed=[k for k,v in fields.items() if not v]
    if failed:
        print("CPU_STAGE_READBACK_MISMATCH="+json.dumps({"fields":failed,"observed_cpu":{k:cpu.get(k) for k in ("id","vcpuCount","memory")},"region":pod.get("dataCenterId"),"disk":pod.get("disk"),"price":str(pod.get("costPerHr",pod.get("cost"))),"mounts_match":fields["mounts"]}),flush=True)
        raise PermissionError("CPU placement differs: "+",".join(failed))
    return pod
def main():
    marker=os.environ["GITHUB_SHA"];mode=os.sys.argv[1]
    if os.environ.get("GITHUB_REPOSITORY")!="kys928/Hephaestus" or os.environ.get("GITHUB_REF")!="refs/heads/feature/anvil-integration" or os.environ.get("GITHUB_RUN_ATTEMPT")!="1" or os.environ.get("GITHUB_ACTOR")!="kys928":raise PermissionError("fresh authorized activation required")
    identity=Identity(marker);box=mailbox(marker)
    with TemporaryDirectory() as tmp:
        provider=provider_for("EU-CZ-1",Path(tmp)/"provider")
        if mode=="prime":
            if identity.discover(provider) or box.allocation_intent(PLAN):raise PermissionError("stage already consumed")
            print("CPU_STAGE_WATCHDOG_READY=true",flush=True);return
        known=set();terminal=None
        if mode=="watch":
            jobs=audit.read_json(audit.GITHUB+"/actions/runs/"+os.environ["GITHUB_RUN_ID"]+"/jobs",os.environ["GITHUB_TOKEN"])["jobs"]
            start=datetime.fromisoformat(next(j["started_at"] for j in jobs if j["name"]=="watchdog" and j["status"]=="in_progress").replace("Z","+00:00"))
            try:
                while now()<start+timedelta(seconds=LEASE-120):
                    rows=identity._known_live(provider,known)
                    if rows:
                        intent=box.allocation_intent(PLAN)
                        if not intent or len(rows)!=1:raise PermissionError("unexpected stage Pod")
                        check(identity,rows[0],intent["placement"])
                    try:terminal=box.read_message("terminal-request")
                    except FileNotFoundError:pass
                    if terminal and terminal.get("cleanup"):break
                    time.sleep(5)
            finally:
                clean=identity.cleanup(provider,known_ids=known)
                report={"cleanup":clean,"known":sorted(known),"activation":marker,"plan_ref":PLAN}
                box.publish_message("terminal-review",report)
                print("CPU_STAGE_WATCHDOG_TERMINAL="+json.dumps(report),flush=True)
            return
        failure=None;result=None;selected=None;stage="preflight"
        try:
            audit.WATCHDOG_FILE="anvil-parallel-stage-watchdog.yml"
            hard=audit.active_watchdog(marker,lease_seconds=LEASE);deadline=hard-timedelta(seconds=180)
            if identity.discover(provider) or box.allocation_intent(PLAN):raise PermissionError("stage already consumed")
            selected=select(provider);print("CPU_STAGE_SELECTED="+json.dumps(selected),flush=True)
            manifest=json.loads((ROOT/"configs/models/anvil_sequential_model_files.json").read_bytes())
            assert digest(manifest)=="sha256:8733d63099a9922863416cf50ad612cc3c3fcafd63404dc8c931f4cf92a63885"
            data={r:manifest[r] for r in ("controller","evaluator","judge")}
            token=token_hex(32);print("::add-mask::"+token,flush=True)
            # Compact manifest inside compressed source, not a large provider env field.
            source=(ROOT/"scripts/anvil_parallel_base_stage.py").read_text()
            source=source.replace('M=json.loads(os.environ["ANVIL_STAGE_MANIFEST"])', "M="+repr(data),1)
            if 'M=json.loads(os.environ["ANVIL_STAGE_MANIFEST"])' in source:raise RuntimeError("manifest embedding failed")
            compile(source,"stage-worker","exec")
            entry,cmd=gateway_launch(source.encode())
            # Known working CPU command form; no direct TCP mapping prerequisite.
            cmd=["python","-c"]+cmd;entry=[]
            box.consume_allocation(PLAN,{"schema":"anvil.first-live-allocation-intent.v1","plan_ref":PLAN,"activation":marker,"placement":selected,"deadline":deadline.isoformat()})
            body={"name":BASE,"cpu":{"id":selected["sku"],"vcpuCount":selected["vcpus"]},"cloud":"SECURE","dataCenterIds":[selected["region"]],"image":"python:3.12-slim","disk":DISK,"mounts":MOUNTS,"ports":["8787/http"],"entrypoint":entry,"cmd":cmd,"env":{"ANVIL_LIVE_ACTIVATION":marker,"ANVIL_STAGE_TOKEN":token}}
            stage="provider_create"
            print("CPU_STAGE_REQUEST_SHAPE="+json.dumps({"cmd_bytes":sum(len(x.encode()) for x in cmd),"env_keys":sorted(body["env"]),"mounts":body["mounts"],"disk":DISK,"cpu":body["cpu"],"ports":body["ports"]}),flush=True)
            provider=provider_for(selected["region"],Path(tmp)/"provider")
            pod=provider._create_pod(body,operation_id=marker);pid=identity.owned(pod);known.add(pid)
            print("CPU_STAGE_POD="+pid,flush=True)
            def read():return check(identity,provider.get_pod(pid),selected)
            stage="provider_readback"
            read()
            stage="worker_report"
            client=AnvilGatewayClient(pid,token,deadline)
            while now()<deadline:
                try:
                    read()
                    result=client.request("/report")
                except (OSError,TimeoutError,ValueError):time.sleep(5);continue
                print("CPU_STAGE_PROGRESS="+json.dumps(result,sort_keys=True),flush=True)
                if result.get("status")=="complete":
                    if result.get("receipt",{}).get("payload_bytes")!=SCOPE["max_base_bytes"] or result["receipt"].get("all_sha256_verified") is not True:raise RuntimeError("incomplete cache receipt")
                    break
                if result.get("status")=="failed":raise RuntimeError("parallel staging worker failed")
                time.sleep(5)
            else:raise TimeoutError("staging lease expired")
        except Exception as e:
            chain=[];cause=e
            while cause is not None and len(chain)<8:
                code=getattr(cause,"status_code",getattr(cause,"code",None))
                row={"type":type(cause).__name__,"http_status":code if type(code) is int and 100<=code<=599 else None}
                # Never print provider raw response: it may echo request credentials.
                if hasattr(cause,"read") and row["http_status"]:
                    try:
                        message=cause.read(8192).decode("utf-8","replace").lower()
                        # Report only fixed vocabulary, not arbitrary provider text.
                        row["body_bytes"]=len(message.encode("utf-8"))
                        row["body_sha256"]=sha256(message.encode("utf-8")).hexdigest()
                        row["signals"]=[x for x in ("vcpu","capacity","stock","datacenter","mount","volume","disk","image","entrypoint","command","env","port","validation","rate limit","quota","insufficient","permission","invalid","name","length","long","maximum","characters","cpu","resource","not supported","bad request","failed","unsupported","limit") if x in message]
                    except Exception:pass
                chain.append(row);cause=cause.__cause__
            failure={"stage":stage,"type":type(e).__name__,"cause_chain":chain,"detail":str(e) if str(e) in ("no fundable CPU configuration","parallel staging worker failed","staging lease expired") else None}
        finally:
            clean=identity.cleanup(provider,known_ids=known)
            report={"activation":marker,"plan_ref":PLAN,"placement":selected,"known":sorted(known),"cleanup":clean,"failure":failure,"result":result}
            box.publish_message("terminal-request",report)
            print("CPU_STAGE_TERMINAL="+json.dumps(report,sort_keys=True),flush=True)
            output=Path(os.environ["RUNNER_TEMP"])/"cpu-stage-result.json";output.write_bytes(canonical_bytes(report))
        if failure:raise SystemExit(1)
if __name__=="__main__":main()
