from pathlib import Path
import anvil_posthoc_eval_20261226 as h
registry=Path("configs/models/hephaestus_role_model_stack_v1.json").read_bytes()
plan=h.freeze(registry)
assert h.digest(plan)=="sha256:a46bb47cd9d1696e4765bc512cc0659b7a1ab7971f37ee2cbb291d2a4db5fc45"
try:h.freeze(registry+b" ")
except PermissionError:pass
else:raise AssertionError("registry mutation accepted")
from hephaestus.schemas.anvil_ctde import PolicyIdentity,digest
from hephaestus.llm.anvil_ctde_actor import PolicySample,schema_for
class Actor:
    def __init__(self,r,ref):self.identity=PolicyIdentity(r,ref);self.dirty=False
    def sample(self,obs,seed,max_tokens):
        opts=obs["allowed_options"]; option="stop_unresolved" if "stop_unresolved" in opts else opts[0]
        return PolicySample({"option":option,"rationale":"Fixture only","evidence_refs":[],"prediction":"inconclusive"},(1,),(2,),-1.,self.identity.checkpoint_ref,digest(schema_for(obs)),"eos")
rows=[]
report=h.run_frozen(plan,registry,Actor,lambda c,a:True,lambda row: rows.append(row) is None)
assert report["complete"] and report["completed_rows"]==84 and all(r["ties"]==12 for r in report["reports"].values())
assert not h.summarize(plan,rows[:-1])["complete"]
try:h.summarize(plan,rows+[rows[0]])
except ValueError:pass
else:raise AssertionError("duplicate accepted")
try:h.run_frozen(plan,registry,Actor,lambda c,a:False,lambda row:True)
except PermissionError:pass
else:raise AssertionError("lease bypass")
print("PASS: 84 replays, 72 paired ties, partial reporting, duplicate rejection, lease rejection", h.digest(plan))

prefix=[]
partial=h.run_frozen(plan,registry,Actor,lambda c,a:True,lambda row:prefix.append(row) is None,maximum_rows=2)
assert [r["arm"] for r in prefix]==["original","trained"] and partial["reports"]["trained"]["n"]==1 and not partial["complete"]
print("PASS: minimum paired prefix is incomplete, not full scientific evaluation")
