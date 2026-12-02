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
import ast
from hephaestus.schemas.anvil_ctde import ROLES,digest
from hephaestus.llm.role_contract import RoleTask,RoleEvidence

SOURCE_COMMIT="c831bbfc0e2054d54fccd1ef374fd84722612c79"
BUILDER_PATH="scripts/build_role_mastery_v1.py"
BUILDER_BLOB="1bd972e187fa9d73573e5560c61eabb7fb426f8d"
RUNNER_PATH="scripts/run_role_mastery_v1.py"
RUNNER_BLOB="f3659cf74dec87398c550569ab50eff28c317048"
ORIGINAL_PACK_SHA256="6f4bb3b8c8312a4189136ea961e8fa32629c02fa5459e18fa960670badb203b3"

def _source(repo,path,expected):
    retained=Path(repo)/"ctde-frozen-source"/path
    raw=retained.read_bytes() if retained.is_file() else subprocess.check_output(["git","show",SOURCE_COMMIT+":"+path],cwd=Path(repo),timeout=30)
    blob=sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
    if blob!=expected:raise PermissionError("original training source identity differs")
    return raw

def _builder(repo):
    namespace={"__name__":"anvil_frozen_training_builder"}
    exec(compile(_source(repo,BUILDER_PATH,BUILDER_BLOB),BUILDER_PATH,"exec"),namespace)
    return namespace

def original_train_cases(repo,role):
    if role not in ROLES:raise ValueError("unknown original role")
    namespace=_builder(repo)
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
        builder=_builder(repo)
        # Execute only the exact pinned original role_prompt function, not the
        # historical runner entry point or its evaluation/training routines.
        tree=ast.parse(_source(repo,RUNNER_PATH,RUNNER_BLOB),filename=RUNNER_PATH)
        selected=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=="role_prompt"]
        if len(selected)!=1:raise ValueError("original prompt source differs")
        from typing import Any
        namespace={"Any":Any}
        exec(compile(ast.Module(body=selected,type_ignores=[]),RUNNER_PATH,"exec"),namespace)
        pack={"role_rules":builder["ROLE_RULES"],"contract_vocabulary":builder["VOCAB"],
              "response_schema":{"required_exact_keys":["decision","action","primary_variable","confidence","evidence_refs","uncertainties","rationale"]}}
        for case,target in original_train_cases(repo,role):
            user=namespace["role_prompt"](pack,case)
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
                       "source_commit":SOURCE_COMMIT,"builder_blob":BUILDER_BLOB,"runner_blob":RUNNER_BLOB,
                       "prompt_recipe":"original-role-prompt-and-assistant-boundary",
                       "original_full_pack_sha256":ORIGINAL_PACK_SHA256,
                       "original_full_pack_recomputed":False,"split":"train","case_ids":case_ids,
                       "row_refs":[digest(row) for row in self.rows]}
        self.manifest_ref=digest(self.manifest)
    def sample(self,count,seed):
        if not 1<=count<=len(self.rows):raise ValueError("invalid replay batch size")
        return Random(seed).sample(self.rows,count)
    def admits(self,rows):
        return bool(rows) and all(digest(row) in self.members for row in rows)
