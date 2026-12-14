"""Operator-owned content-addressed recovery; never live SQLite on Global."""
import json,sqlite3,re
from pathlib import Path
from hashlib import sha256
from hephaestus.schemas.anvil_ctde import canonical,digest

LEGACY_ID="b99b7440abf1491a9385245636890aa8097ba021"
LEGACY_PLAN_REF="sha256:6016d5670d3883b0230373c85c3166b394f52611d1fe3674772658cdb181d798"
# Exact successful real update observed in the operator's December 13 log.
PERSISTED_JUDGE_REF="sha256:de22aa4efb5492ad02a8e0c6edd2747d8dfe3a6062155127fe65c0bff67de308"
PERSISTED_DIAGNOSIS_REF="sha256:6ea615f84e0c18e2fd994af435b6fee49e6843326a0830971c985293666ee22e"
SEALED_PLANNER_REF="sha256:bad20aa6fa09ff57653cb9ee75f8d8fc247915b12ca72cbdf528c08cdfb33178"
SCHEMAS={"anvil.cooperative-trajectory.v1","anvil.ctde-counterfactual-branch.v1",
         "anvil.ctde-credit.v1","anvil.manual-role-update.v1","anvil.manual-sealed-update.v1"}

def scientific_binding(plan):
    return {k:plan[k] for k in ("schema","sku","campaign","protocol_ref","registry_ref",
        "model_manifest_ref","train_scenarios_ref","replay_refs","retention",
        "protected_evaluation","production_promotion","opportunity_protocol_ref","training_runtime_ref")}

def write_immutable(path,raw):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.is_symlink():raise PermissionError("recovery path is linked")
    if not path.exists():
        with path.open("xb") as stream:stream.write(raw)
    if path.read_bytes()!=raw:raise PermissionError("recovery bytes differ")

class RecoveryRecords:
    def __init__(self,source,plan,*,resume):
        self.source=Path(source)
        self.remote=self.source/"manual-v2"
        self.documents={}
        if self.source.is_symlink() or self.remote.is_symlink():raise PermissionError("linked recovery root")
        binding=scientific_binding(plan)
        if resume:
            if not self.source.is_dir():raise FileNotFoundError("recovery archive absent")
            if (self.source/"plan.json").is_file():
                old=json.loads((self.source/"plan.json").read_bytes())
                if (self.source.name!=LEGACY_ID or digest(old)!=LEGACY_PLAN_REF
                        or scientific_binding(old)!=binding):
                    raise PermissionError("original recovery plan differs")
                # Original operator's byte-verified backup, copied after exit.
                uri=(self.source/"state.sqlite").resolve().as_uri()+"?mode=ro&immutable=1"
                with sqlite3.connect(uri,uri=True) as db:
                    if db.execute("PRAGMA integrity_check").fetchall()!=[("ok",)]:
                        raise PermissionError("recovery journal integrity differs")
                    for (raw,) in db.execute("SELECT payload_json FROM state_records WHERE collection=? ORDER BY sequence",
                            ("anvil.ctde.trajectories",)):
                        row=json.loads(raw)
                        if row["episode_id"]!=plan["campaign"]["campaign_id"]+"-0":continue
                        ref=row["trajectory_ref"]
                        if not re.fullmatch(r"sha256:[a-f0-9]{64}",ref):raise PermissionError("invalid legacy reference")
                        h=ref[7:]
                        path=self.source/"objects"/"objects"/"sha256"/h[:2]/h
                        self._add_bytes(path.read_bytes(),h)
            elif not (self.remote/"binding.json").is_file():
                raise FileNotFoundError("no prior manual recovery binding")
        elif self.source.exists():
            raise FileExistsError("fresh recovery ID already exists")
        write_immutable(self.remote/"binding.json",canonical(binding))
        for path in sorted((self.remote/"records").glob("*.json")):
            if path.is_symlink() or not re.fullmatch(r"[a-f0-9]{64}",path.stem):
                raise PermissionError("invalid recovery record path")
            self._add_bytes(path.read_bytes(),path.stem)
        print("ANVIL_RECOVERY_RECORDS="+json.dumps({"id":self.source.name,"available":len(self.documents)}),flush=True)

    def _add_bytes(self,raw,h):
        if sha256(raw).hexdigest()!=h:raise PermissionError("recovery object hash differs")
        doc=json.loads(raw)
        if canonical(doc)!=raw:raise PermissionError("noncanonical recovery object")
        if doc.get("schema") in SCHEMAS:self.documents["sha256:"+h]=doc

    def retain(self,doc):
        if doc.get("schema") not in SCHEMAS:return
        raw=canonical(doc);ref=digest(doc)
        write_immutable(self.remote/"records"/(ref[7:]+".json"),raw)
        self.documents[ref]=doc

    def require_role_checkpoint(self,role,expected_ref):
        _,record=self.matching("anvil.manual-role-update.v1",
            lambda d:d["receipt"]["role"]==role)
        if record is None:raise PermissionError("required persisted specialist receipt missing: "+role)
        receipt=record["receipt"];checkpoint=record["checkpoint"]
        if (checkpoint["policy_ref"]!=expected_ref or checkpoint.get("cold_reload_verified") is not True
                or digest(checkpoint["manifest"])!=expected_ref
                or checkpoint["manifest"]["optimizer_receipt"]!=receipt
                or receipt["optimizer_updates"]!=1 or receipt["changed_parameters"]<=0):
            raise PermissionError("required persisted specialist receipt differs: "+role)
        return record

    def matching(self,schema,predicate):
        found=[(ref,doc) for ref,doc in self.documents.items()
               if doc.get("schema")==schema and predicate(doc)]
        if len(found)>1:raise PermissionError("ambiguous recovery evidence; no silent selection")
        return found[0] if found else (None,None)
