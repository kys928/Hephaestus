"""Private journal broker for inference controller and independently running watchdog."""
from datetime import datetime,timezone,timedelta
from pathlib import Path
import json,os,time,base64
from hashlib import sha256
from urllib.request import Request,urlopen
from hephaestus.storage.filesystem import FileSystemArtifactStore
from hephaestus.storage.verified import read_verified_json
from hephaestus.schemas.anvil_ctde import canonical,digest
from anvil_posthoc_eval_admission_20261226 import validate_admission,ref
def now():return datetime.now(timezone.utc)
def jobs():
    request=Request("https://api.github.com/repos/kys928/Hephaestus/actions/runs/"+os.environ["GITHUB_RUN_ID"]+"/jobs",
        headers={"Authorization":"Bearer "+os.environ["GITHUB_TOKEN"],"Accept":"application/vnd.github+json"})
    with urlopen(request,timeout=10) as r:return json.load(r)["jobs"]
def active_job(name):
    rows=[j for j in jobs() if j["name"]==name and j["status"]=="in_progress"]
    if len(rows)!=1:raise PermissionError("independent job not active")
    return rows[0]

class Broker:
    def __init__(self,box,root,bound,*,mode):
        self.box=box;self.root=Path(root);self.bound=bound;self.mode=mode;self.retained=0
    def read(self,name):
        try:return self.box.read_message({'scope':'watchdog-create-request','grant':'watchdog-create-grant','terminal':'terminal-request','abort':'watchdog-abort','review':'terminal-review'}.get(name,name))
        except FileNotFoundError:return None
    def watchdog_grant(self,scope):
        self.box.publish_message("watchdog-create-request",scope)
        while now()<datetime.fromisoformat(scope["work_deadline"]):
            answer=self.read("grant")
            if answer is not None:return answer
            active_job("watchdog")
            time.sleep(3)
        raise TimeoutError("watchdog grant")
    def watchdog_still_active(self,scope):
        try:j=active_job("watchdog")
        except Exception:return False
        grant=self.read("grant")
        return grant is not None and grant["scope_ref"]==ref(scope) and grant["run_id"]==str(j["id"]) and self.read("abort") is None
    def consume_once(self,scope,admitted):
        if self.watchdog_still_active(scope) is not True:raise PermissionError("watchdog missing")
        live=self.bound.readonly_admission(scope)
        if validate_admission(scope,now=now(),watchdog=self.read("grant"),live=live)!=admitted:
            raise PermissionError("live admission changed")
        intent={"schema":"anvil.first-live-allocation-intent.v1","plan_ref":scope["allocation_ref"],"activation":self.bound.identity.marker,"scope":scope,"admission":admitted}
        self.box.consume_allocation(scope["allocation_ref"],intent)
        return self.box.allocation_intent(scope["allocation_ref"])==intent
    def retain_verified(self,name,packet):
        store=FileSystemArtifactStore(self.root/"artifacts")
        raw=canonical(packet)
        if len(raw)>32*1024*1024:raise ValueError("private packet ceiling")
        refs=[];restored=bytearray()
        for i in range(0,len(raw),1024*1024):
            chunk={"base64":base64.b64encode(raw[i:i+1024*1024]).decode()}
            r=store.put_bytes(canonical(chunk),media_type="application/json").artifact_ref
            self.box.retain(r,store)
            got=read_verified_json(self.box,r)
            restored.extend(base64.b64decode(got["base64"],validate=True));refs.append(r)
        if bytes(restored)!=raw:return False
        self.box.publish_message(f"telemetry-{self.retained:06d}",{"name":name,"sha256":sha256(raw).hexdigest(),"chunks":refs,"bytes":len(raw)})
        self.retained+=1
        return True
    def publish_terminal(self,row):self.box.publish_message("terminal-request",row)
    def publish_independent_grant(self,scope):
        if self.mode!="watchdog":raise PermissionError("not independent watchdog")
        j=active_job("watchdog");c=active_job("controller")
        if scope["controller_run_id"]!=str(c["id"]):raise PermissionError("controller identity differs")
        grant={"scope_ref":ref(scope),"independent":True,"state":"armed","run_id":str(j["id"])}
        validate_admission(scope,now=now(),watchdog=grant,live=self.bound.readonly_admission(scope))
        self.box.publish_message("watchdog-create-grant",grant)
    def read_terminal(self,scope):return self.read("terminal")
    def publish_abort(self,scope):
        if self.read("abort") is None:self.box.publish_message("watchdog-abort",{"scope_ref":ref(scope),"reason":"independent_observation_failed"})
    def abort_requested(self,scope):return self.read("abort") is not None
    def publish_review(self,review):self.box.publish_message("terminal-review",review)
    def wait_bounded(self):time.sleep(8)

    def verify_pair_receipt(self):
        from anvil_posthoc_eval_20261226 import freeze,summarize
        rows=[]
        for i in range(3):
            meta=self.read(f"telemetry-{i:06d}")
            if meta is None:return False
            raw=b"".join(base64.b64decode(read_verified_json(self.box,r)["base64"],validate=True) for r in meta["chunks"])
            if len(raw)!=meta["bytes"] or sha256(raw).hexdigest()!=meta["sha256"]:raise PermissionError("independent retained evidence differs")
            packet=json.loads(raw)
            if i<2:
                if packet["row_ref"]!=digest(packet["row"]):raise PermissionError("row digest differs")
                rows.append(packet["row"])
            else:
                from anvil_posthoc_eval_controller_20261226 import verify_split_guards
                verify_split_guards(packet)
                registry=(Path(__file__).resolve().parents[1]/"configs/models/hephaestus_role_model_stack_v1.json").read_bytes()
                if meta["name"]!="result.json" or summarize(freeze(registry),rows)!=packet["report"]:raise PermissionError("paired report differs")
                terminal=self.read("terminal")
                return bool(terminal and terminal["result_ref"]==digest(packet) and terminal["failure"] is None)
        return False
