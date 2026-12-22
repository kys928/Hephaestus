"""Read-only final Anvil population export verification; never loads a model.
Run with --inventory first. --verify hashes all committed files; no writes to Global.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
import re
import sqlite3
import tempfile
from time import monotonic

RECOVERY = "b99b7440abf1491a9385245636890aa8097ba021"
ROLES = {"judge", "diagnosis", "planner", "controller", "evaluator"}
PINS = {
    "judge": "sha256:de22aa4efb5492ad02a8e0c6edd2747d8dfe3a6062155127fe65c0bff67de308",
    "diagnosis": "sha256:6ea615f84e0c18e2fd994af435b6fee49e6843326a0830971c985293666ee22e",
    "planner": "sha256:bad20aa6fa09ff57653cb9ee75f8d8fc247915b12ca72cbdf528c08cdfb33178",
}
RUNTIME = "sha256:1f04f3ca5d2e88cd27621b0a348012313bf6687368fbf190bb7bcae8a8911419"
OPTIMIZER = "sha256:520cb74e29d46b535cfdf9e4f44391675f0ccaeccee6a7621b447fb0703d905f"
OPPORTUNITY = "sha256:bd99b62b5b63d9d70493939206cf908623220fb5b17d6e3b55e0470adaf17eec"
REPLAY = {"judge":"sha256:5175cf51c446e02aed6b4413d2bfadd976047be0dd9d4d9425bdc58760998a70","diagnosis":"sha256:5bf7ffd6a3fb234066ba69921d47c8873e82131daf08776f896ed79a64eca7ef","planner":"sha256:5ab9b177641e1921879843eed45c60d14ad5974a9339f40fc6cbaf7e19535337","controller":"sha256:dafeef5d4a936e246746ef74dcaa252440f4c0d32d801da3e2bcfaf7860069b8","evaluator":"sha256:2546acce2568b95aebdb1f0c648059a9aac4940dee36c1441e2fec331237c682"}
CAMPAIGN = "ctde-manual-fp32-training-20261213-01"
MAX_BYTES = 360_000_000_000
REF = re.compile(r"sha256:[0-9a-f]{64}")
HEX = re.compile(r"[0-9a-f]{64}")

def require(value, message):
    if not value:
        raise ValueError(message)

def canonical(doc):
    return json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()

def digest(doc):
    return "sha256:" + sha256(canonical(doc)).hexdigest()

def file_at(root, name):
    rel = PurePosixPath(name)
    require(not rel.is_absolute() and rel.parts and not set(rel.parts)&{".",".."} and "\\" not in name, "unsafe path")
    path = root.joinpath(*rel.parts)
    require(path.resolve() == path and path.is_file() and not path.is_symlink(), "invalid export member")
    return path

def json_file(path, limit=64*1024*1024):
    require(path.is_file() and not path.is_symlink() and path.resolve()==path, "invalid JSON file")
    require(path.stat().st_size <= limit, "oversize JSON record")
    raw=path.read_bytes()
    doc=json.loads(raw)
    require(canonical(doc)==raw, "noncanonical evidence")
    return doc

def file_hash(path, deadline):
    h=sha256(); n=0
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b""):
            require(monotonic()<deadline, "verification deadline")
            h.update(chunk); n+=len(chunk)
    return {"bytes":n,"sha256":h.hexdigest()}

def role_records(mount):
    records=mount/"anvil-recovery"/RECOVERY/"manual-v2"/"records"
    require(records.is_dir() and records.resolve()==records,"recovery records absent")
    roles={}
    for path in sorted(records.glob("*.json")):
        require(HEX.fullmatch(path.stem),"invalid recovery record name")
        doc=json_file(path)
        require(digest(doc)=="sha256:"+path.stem,"recovery identity differs")
        if doc.get("schema")!="anvil.manual-role-update.v1": continue
        rr,cp=doc["receipt"],doc["checkpoint"]
        role=rr["role"]
        require(role in ROLES and role not in roles,"duplicate or unknown role")
        ref=cp["policy_ref"]
        require(REF.fullmatch(ref) and (role not in PINS or PINS[role]==ref),"role pin mismatch")
        require(cp["cold_reload_verified"] is True and digest(cp["manifest"])==ref and cp["manifest"]["optimizer_receipt"]==rr,"checkpoint commitment mismatch")
        require(rr["optimizer_updates"]==1 and type(rr["changed_parameters"]) is int and rr["changed_parameters"]>0 and rr["training_runtime_ref"]==RUNTIME and rr["optimizer_profile_ref"]==OPTIMIZER and rr["promotion_authorized"] is False and rr["role_replay_manifest_ref"]==REPLAY[role],"invalid optimizer evidence")
        require(cp["manifest"]["role"]==role and cp["manifest"]["production_promotion_authorized"] is False,"role manifest mismatch")
        roles[role]=(ref,doc)
    return roles

def verify(mount, *, full=False, seconds=1800, workers=2):
    mount=Path(mount).resolve(strict=True)
    require(os.path.ismount(mount),"Global volume must be mounted, not a local fallback")
    return verify_tree(mount,full=full,seconds=seconds,workers=workers)

def verify_tree(mount,*,full=False,seconds=1800,workers=2):
    deadline=monotonic()+seconds
    root=mount/"anvil-ctde-population-exports-v1"/RECOVERY
    require(root.is_dir() and root.resolve()==root,"population destination absent")
    records=role_records(mount)
    refs={role:pair[0] for role,pair in records.items()}
    files_expected={}
    role_bytes={}
    for role,(ref,record) in records.items():
        p="weights/policy-"+ref[7:]
        path=file_at(root,p+"/manifest.json")
        manifest=json_file(path)
        require(digest(manifest)==ref and manifest==record["checkpoint"]["manifest"],"retained manifest differs")
        manifest_bytes=canonical(manifest)
        files_expected[p+"/manifest.json"]={"bytes":len(manifest_bytes),"sha256":sha256(manifest_bytes).hexdigest()}
        role_bytes[role]=0
        for name,item in manifest["files"].items():
            f=file_at(root,p+"/"+name)
            require(type(item["bytes"]) is int and item["bytes"]>=0 and HEX.fullmatch(item["sha256"]) and f.stat().st_size==item["bytes"],"role member size/hash commitment differs")
            files_expected[p+"/"+name]=item
            role_bytes[role]+=item["bytes"]
    result={"role_refs":refs,"role_bytes":role_bytes,"role_receipts_verified":len(refs),"population_manifest_present":(root/"population.json").is_file(),"state_snapshot_present":(root/"export-state.sqlite").is_file(),"object_count":sum(p.is_file() for p in (root/"objects").rglob("*")),"full_verified":False}
    if not result["population_manifest_present"]:
        result["status"]="unpublished_population"
        return result
    doc=json_file(root/"population.json")
    require(set(refs)==ROLES and doc["schema"]=="anvil.ctde-population-export.v1" and doc["campaign_id"]==CAMPAIGN and doc["current"]==refs and doc["production_promotion_authorized"] is False,"population identity mismatch")
    files=doc["files"]
    require(type(doc["total_bytes"]) is int and 0<doc["total_bytes"]<=MAX_BYTES and doc["maximum_bytes"]==MAX_BYTES and sum(item["bytes"] for item in files.values())==doc["total_bytes"],"population byte budget mismatch")
    require(all(files.get(name)==item for name,item in files_expected.items()),"population omits committed role files")
    require({name for name in files if name.startswith("weights/")}==set(files_expected),"extra weight members")
    require("export-state.sqlite" in files,"missing journal snapshot")
    actual=set()
    for path in root.rglob("*"):
        require(not path.is_symlink(),"linked export member")
        if path.is_file() and path != root/"population.json":
            actual.add(path.relative_to(root).as_posix())
    require(actual==set(files),"population file roster differs")
    for name,item in files.items():
        require(type(item["bytes"]) is int and item["bytes"]>=0 and HEX.fullmatch(item["sha256"]) and file_at(root,name).stat().st_size==item["bytes"],"invalid export file commitment")
        if name.startswith("objects/"):
            require(name=="objects/objects/sha256/"+item["sha256"][:2]+"/"+item["sha256"],"invalid object key")
        else: require(name=="export-state.sqlite" or name in files_expected,"unknown export member")
    def obj(ref):
        require(REF.fullmatch(ref),"invalid reference")
        h=ref[7:]
        path=file_at(root,"objects/objects/sha256/"+h[:2]+"/"+h)
        value=json_file(path)
        require(digest(value)==ref,"object digest differs")
        return value
    snapshot=file_at(root,"export-state.sqlite")
    require(snapshot.stat().st_size<=128*1024*1024,"snapshot exceeds bounded metadata read")
    raw=snapshot.read_bytes()
    require({"bytes":len(raw),"sha256":sha256(raw).hexdigest()}==files["export-state.sqlite"],"snapshot digest differs")
    with tempfile.TemporaryDirectory() as d:
        local=Path(d)/"snapshot.sqlite"; local.write_bytes(raw)
        with sqlite3.connect(local.as_uri()+"?mode=ro&immutable=1",uri=True) as db:
            require(db.execute("PRAGMA integrity_check").fetchall()==[("ok",)],"snapshot integrity differs")
            rows=[json.loads(r[0]) for r in db.execute("SELECT payload_json FROM state_records WHERE collection=? ORDER BY sequence",("anvil.ctde.sequential_frontiers",))]
    rows=[row for row in rows if row["campaign_id"]==CAMPAIGN]
    require(len(rows)==2 and [row["next_epoch"] for row in rows]==[0,1] and rows[-1]["frontier_ref"]==doc["frontier_ref"],"invalid committed frontier chain")
    first,last=[obj(row["frontier_ref"]) for row in rows]
    require(first["previous_frontier_ref"] is None and first["next_epoch"]==0 and last["previous_frontier_ref"]==rows[0]["frontier_ref"] and last["next_epoch"]==1 and last["current"]==refs and last["archive"]=={r:[ref] for r,ref in refs.items()},"frontier scope differs")
    res=obj(last["result_ref"])
    require(digest(res)==last["result_ref"] and res["schema"]=="anvil.ctde-epoch-result.v1" and res["epoch"]==0 and res["production_promotion_authorized"] is False,"result identity differs")
    require(res["actual_actor_optimizer_updates"]==5 and set(res["roles"])==ROLES,"incomplete cooperative result")
    for role,ref in refs.items():
        row=res["roles"][role]
        receipt=obj(row["receipt_ref"])
        require(row["policy_ref"]==ref and receipt["receipt"]==records[role][1]["receipt"] and {k:v for k,v in receipt["checkpoint"].items() if k!="path"}=={k:v for k,v in records[role][1]["checkpoint"].items() if k!="path"},"role receipt mismatch")
    credits=[obj(ref) for ref in res["credit_refs"]]
    require(len(credits)==5 and {x["anchor"] for x in credits}==ROLES and all(x["opportunity_protocol_ref"]==OPPORTUNITY and x["alternatives"] and x["scripted_prefix"]["scripted_actor_credit"] is False for x in credits),"credit evidence mismatch")
    require(len(res["trajectory_refs"])==5 and len(set(res["trajectory_refs"]))==5,"trajectory roster differs")
    for ref in res["trajectory_refs"]: obj(ref)
    branch_refs={alt["branch_ref"] for credit in credits for row in credit["alternatives"] for alt in row["alternatives"]}
    require(len(branch_refs)==24,"counterfactual branch roster differs")
    for ref in branch_refs: obj(ref)
    for frontier in (first,last):
        h=frontier["state_ref"][7:]
        require(REF.fullmatch(frontier["state_ref"]) and "objects/objects/sha256/"+h[:2]+"/"+h in files,"missing critic/RNG state")
    result["counterfactual_branches"]=len(branch_refs)
    result.update(status="metadata_verified",population_export_ref=digest(doc),frontier_ref=doc["frontier_ref"],total_bytes=doc["total_bytes"],file_count=len(files))
    if full:
        def check(pair):
            name,item=pair
            require(file_hash(file_at(root,name),deadline)==item,"population member hash differs")
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(check,sorted(files.items(),key=lambda x:-x[1]["bytes"])))
        result.update(status="verified",full_verified=True)
    return result

def verify_actor_checkpoints(mount, *, seconds=2640, workers=2):
    mount=Path(mount).resolve(strict=True)
    require(os.path.ismount(mount),"Global mount absent")
    inventory=verify_tree(mount)
    records=role_records(mount)
    require(set(records)==ROLES,"five role receipts required")
    root=mount/"anvil-ctde-population-exports-v1"/RECOVERY
    deadline=monotonic()+seconds
    out={}
    for role in sorted(records):
        ref,record=records[role]
        prefix="weights/policy-"+ref[7:]
        path=root/prefix
        man=json_file(path/"manifest.json")
        require(digest(man)==ref and man==record["checkpoint"]["manifest"],"manifest mismatch")
        roster={}
        for f in path.rglob("*"):
            require(not f.is_symlink(),"linked checkpoint member")
            if f.is_file() and f != path/"manifest.json":
                roster[f.relative_to(path).as_posix()]=f.stat().st_size
        require(roster=={name:item["bytes"] for name,item in man["files"].items()},"checkpoint roster mismatch")
        def check(pair):
            name,item=pair
            require(file_hash(file_at(root,prefix+"/"+name),deadline)==item,"checkpoint bytes mismatch for "+role)
            return item["bytes"]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            total=sum(pool.map(check,sorted(man["files"].items(),key=lambda x:-x[1]["bytes"])))
        out[role]={"policy_ref":ref,"verified_bytes":total,"files":len(man["files"]),"checkpoint_manifest_verified":True,"optimizer_receipt_verified":True}
        print("ANVIL_CHECKPOINT_BYTES="+json.dumps({role:out[role]},sort_keys=True),flush=True)
    return {"roles":out,"total_verified_bytes":sum(x["verified_bytes"] for x in out.values()),"all_five_actor_checkpoints_verified":True,"original_population_manifest_present":inventory["population_manifest_present"],"original_population_export_complete":False,"scientific_claim":False}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mount",type=Path,default=Path("/workspace-global"))
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--inventory",action="store_true")
    mode.add_argument("--verify",action="store_true")
    mode.add_argument("--verify-actors",action="store_true")
    p.add_argument("--seconds",type=int,default=1800)
    p.add_argument("--workers",type=int,default=2)
    a=p.parse_args()
    require(1<=a.workers<=4 and 1<=a.seconds<=3600,"invalid bounded verification")
    if a.verify_actors:
        print("ANVIL_RETAINED_ACTOR_POPULATION="+json.dumps(verify_actor_checkpoints(a.mount,seconds=a.seconds,workers=a.workers),sort_keys=True),flush=True)
        raise SystemExit(0)
    result=verify(a.mount,full=a.verify,seconds=a.seconds,workers=a.workers)
    print("ANVIL_EXPORT_VERIFICATION="+json.dumps(result,sort_keys=True),flush=True)
    if a.verify and not result["full_verified"]: raise SystemExit(2)
