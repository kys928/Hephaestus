"""Recover exact original specialist training rows without accessing dev/cert.

The historical source is pinned by commit AND blob SHA. Only the original
train case builder is invoked; no evaluation partition is regenerated or
passed to optimization.
"""
from hashlib import sha1
from pathlib import Path
from random import Random
import json
import subprocess
from hephaestus.schemas.anvil_ctde import ROLES,digest
from hephaestus.llm.role_contract import RoleTask,RoleEvidence

SOURCE_COMMIT="c831bbfc0e2054d54fccd1ef374fd84722612c79"
BUILDER_PATH="scripts/build_role_mastery_v1.py"
BUILDER_BLOB="1bd972e187fa9d73573e5560c61eabb7fb426f8d"
ORIGINAL_PACK_SHA256="6f4bb3b8c8312a4189136ea961e8fa32629c02fa5459e18fa960670badb203b3"

def original_train_cases(repo,role):
    if role not in ROLES:raise ValueError("unknown original role")
    raw=subprocess.check_output(["git","show",SOURCE_COMMIT+":"+BUILDER_PATH],cwd=Path(repo),timeout=30)
    blob=sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
    if blob!=BUILDER_BLOB:raise PermissionError("original training builder identity differs")
    namespace={"__name__":"anvil_frozen_training_builder"}
    exec(compile(raw,BUILDER_PATH,"exec"),namespace)
    fam=namespace["FAMILIES"][role]
    n=namespace["SPLIT_COUNTS"][role]["train"]
    rows=[]
    for i in range(n):
        case=namespace["build_case"](role,"train",i,fam[i%len(fam)])
        if case["role"]!=role or case["split"]!="train":
            raise PermissionError("nontraining case in role replay")
        rows.append((case,namespace["target"](case)))
    if len({case["case_id"] for case,_ in rows})!=n:
        raise ValueError("duplicate original train cases")
    return rows

def _template_ids(tokenizer,profile,messages,generation_prompt):
    kwargs=dict(profile.get("chat_template_kwargs") or {})
    if profile["load_kind"]=="mistral3":
        cont=bool(messages and messages[-1]["role"]=="assistant" and not generation_prompt)
        enc=tokenizer.apply_chat_template(messages,return_tensors="pt",return_dict=True,
                                           continue_final_message=cont,**kwargs)
    else:
        enc=tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=generation_prompt,
                                           return_tensors="pt",return_dict=True,**kwargs)
    return [int(x) for x in enc["input_ids"][0].tolist()]

class OriginalRoleReplay:
    def __init__(self,repo,role,contract,tokenizer):
        self.role=role
        self.rows=[]
        profile=contract.profile(role)
        case_ids=[]
        for case,target in original_train_cases(repo,role):
            # The frozen RoleMasteryContract reproduces the original role
            # prompt and vocabulary; original assistant boundary below.
            task=RoleTask(role,case["situation"],tuple(RoleEvidence(x["ref"],x["fact"]) for x in case["evidence"]),
                          "replay","replay","role_mastery_replay")
            user=contract.prompt(task)
            answer=json.dumps(target,ensure_ascii=False,separators=(",",":"))
            p=_template_ids(tokenizer,profile,[{"role":"user","content":user}],True)
            f=_template_ids(tokenizer,profile,[{"role":"user","content":user},{"role":"assistant","content":answer}],False)
            lcp=0
            for a,b in zip(p,f):
                if a!=b:break
                lcp+=1
            if not 8<=lcp<len(f)<=1024:raise ValueError("original role replay token boundary differs")
            self.rows.append({"input_ids":f,"assistant_start":lcp})
            case_ids.append(case["case_id"])
        self.members={digest(row) for row in self.rows}
        self.manifest={"schema":"anvil.original-role-replay.v1","role":role,
                       "source_commit":SOURCE_COMMIT,"builder_blob":BUILDER_BLOB,
                       "original_full_pack_sha256":ORIGINAL_PACK_SHA256,
                       "original_full_pack_recomputed":False,"split":"train","case_ids":case_ids,
                       "row_refs":[digest(row) for row in self.rows]}
        self.manifest_ref=digest(self.manifest)
    def sample(self,count,seed):
        if not 1<=count<=len(self.rows):raise ValueError("invalid replay batch size")
        return Random(seed).sample(self.rows,count)
    def admits(self,rows):
        return bool(rows) and all(digest(row) in self.members for row in rows)
