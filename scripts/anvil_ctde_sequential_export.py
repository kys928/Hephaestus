"""Single-writer export of an already committed whole population.

Live state remains on POSIX scratch. The destination is object-backed: no
flock, rename, hardlink, SQLite transaction, or POSIX permission assumption.
The final manifest is written last and read back; partial exports never
constitute a published population. Cross-Pod restore still needs qualification.
"""
from pathlib import Path,PurePosixPath
from hashlib import sha256
import json,os,re
from hephaestus.schemas.anvil_ctde import ROLES,canonical,digest
from hephaestus.training.anvil_ctde_checkpoint import verify_checkpoint

def hash_file(path):
    if path.is_symlink() or not path.is_file():raise PermissionError("nonregular artifact")
    h=sha256();n=0
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(8<<20),b""):h.update(chunk);n+=len(chunk)
    return {"bytes":n,"sha256":h.hexdigest()}

def safe_relative(name):
    p=PurePosixPath(name)
    if p.is_absolute() or not p.parts or any(x in (".","..") for x in p.parts) or "\\" in name:
        raise PermissionError("invalid export member")
    return p

def copy_verified(src,dst,item):
    if dst.exists() or dst.is_symlink():raise FileExistsError("immutable destination already exists")
    dst.parent.mkdir(parents=True,exist_ok=True)
    h=sha256();n=0
    with src.open("rb") as inp,dst.open("xb") as out:
        for chunk in iter(lambda:inp.read(8<<20),b""):
            n+=len(chunk)
            if n>item["bytes"]:raise ValueError("export length exceeds commitment")
            h.update(chunk);out.write(chunk)
    if {"bytes":n,"sha256":h.hexdigest()}!=item or hash_file(dst)!=item:
        raise ValueError("checkpoint export readback differs")

def verify_export(destination,expected_ref):
    destination=Path(destination)
    raw=(destination/"population.json").read_bytes()
    doc=json.loads(raw)
    if canonical(doc)!=raw or digest(doc)!=expected_ref or doc["schema"]!="anvil.ctde-population-export.v1":
        raise PermissionError("population export commitment differs")
    for name,item in doc["files"].items():
        p=destination/safe_relative(name)
        if p.resolve()!=p or hash_file(p)!=item:raise ValueError("export member differs")
    if sum(x["bytes"] for x in doc["files"].values())!=doc["total_bytes"]:
        raise ValueError("export byte accounting differs")
    return doc

def export_population(*,root,journal,frontier_ref,destination,maximum_bytes):
    root=Path(root).resolve(strict=True)
    destination=Path(destination)
    if (destination.resolve()!=destination or destination.is_relative_to(root) or root.is_relative_to(destination)
            or destination.exists() or destination.is_symlink() or type(maximum_bytes) is not int or maximum_bytes<=0):
        raise PermissionError("fresh isolated bounded export required")
    frontier=journal.read(frontier_ref)
    if frontier.get("schema")!="anvil.ctde-sequential-frontier.v1" or frontier.get("next_epoch",0)<1 or set(frontier["current"])!=set(ROLES):
        raise PermissionError("only completed five-role population may be exported")
    # Ensure this is an actual committed latest frontier, not an arbitrary artifact.
    from hephaestus.state.anvil_ctde_sequential import SequentialJournal
    chain=SequentialJournal(journal,frontier["campaign_id"])
    with chain.owner():
        rows=chain.frontiers()
        if not rows or rows[-1]["frontier_ref"]!=frontier_ref:
            raise PermissionError("population frontier is not the committed head")
        files={}
        for role,ref in frontier["current"].items():
            path=root/"weights"/("policy-"+ref[7:])
            manifest=verify_checkpoint(path)
            if manifest["role"]!=role or digest(manifest)!=ref:
                raise PermissionError("checkpoint role or identity differs")
            for f in path.rglob("*"):
                if f.is_symlink():raise PermissionError("checkpoint link")
                if f.is_file():files[f.relative_to(root).as_posix()]=hash_file(f)
        # This is deliberately one-round-only until historical archive export is qualified.
        if frontier["next_epoch"]!=1 or any(frontier["archive"][r]!=[frontier["current"][r]] for r in ROLES):
            raise PermissionError("only one-round export qualified by this contract")
        snapshot=root/"export-state.sqlite"
        journal.repository.snapshot_to(snapshot)
        files[snapshot.name]=hash_file(snapshot)
        for f in (root/"objects").rglob("*"):
            if f.is_symlink():raise PermissionError("artifact store link")
            if f.is_file():
                item=hash_file(f)
                if f.name!=item["sha256"]:raise ValueError("content-addressed evidence differs")
                files[f.relative_to(root).as_posix()]=item
        total=sum(x["bytes"] for x in files.values())
        if total>maximum_bytes:raise PermissionError("persistent artifact byte ceiling exceeded")
        destination.mkdir(parents=True,exist_ok=False)
        for name,item in sorted(files.items()):
            copy_verified(root/safe_relative(name),destination/safe_relative(name),item)
        doc={"schema":"anvil.ctde-population-export.v1","frontier_ref":frontier_ref,
            "campaign_id":frontier["campaign_id"],"current":frontier["current"],
            "files":files,"total_bytes":total,"maximum_bytes":maximum_bytes,
            "production_promotion_authorized":False}
        raw=canonical(doc);ref=digest(doc)
        with (destination/"population.json").open("xb") as out:out.write(raw)
        if verify_export(destination,ref)!=doc:raise ValueError("export verification failed")
        return {"population_export_ref":ref,"total_bytes":total,"readback_verified":True,
                "destination":str(destination),"frontier_ref":frontier_ref}

def restore_population(source,expected_ref,destination):
    """Cold copy from immutable export into a new private POSIX work directory."""
    source=Path(source).resolve(strict=True)
    destination=Path(destination)
    if destination.resolve()!=destination or destination.exists() or destination.is_relative_to(source) or source.is_relative_to(destination):
        raise PermissionError("fresh isolated restore destination required")
    doc=verify_export(source,expected_ref)
    destination.mkdir(parents=True,mode=0o700,exist_ok=False)
    for name,item in sorted(doc["files"].items()):
        path=safe_relative(name)
        target=destination/("state.sqlite" if name=="export-state.sqlite" else path)
        copy_verified(source/path,target,item)
    from hephaestus.storage.sqlite import SQLiteStateRepository
    from hephaestus.storage.filesystem import FileSystemArtifactStore
    from hephaestus.state.anvil_ctde import CooperativeJournal
    from hephaestus.state.anvil_ctde_sequential import SequentialJournal
    journal=CooperativeJournal(SQLiteStateRepository(destination/"state.sqlite",initialize=False),
                                FileSystemArtifactStore(destination/"objects"))
    journal.repository.assert_integrity()
    rows=SequentialJournal(journal,doc["campaign_id"]).frontiers()
    if not rows or rows[-1]["frontier_ref"]!=doc["frontier_ref"]:
        raise PermissionError("restored journal frontier differs")
    frontier=journal.read(doc["frontier_ref"])
    if frontier["current"]!=doc["current"]:raise PermissionError("restored policy roster differs")
    for role,ref in frontier["current"].items():
        manifest=verify_checkpoint(destination/"weights"/("policy-"+ref[7:]))
        if manifest["role"]!=role or digest(manifest)!=ref:raise PermissionError("restored model differs")
    return {"frontier_ref":doc["frontier_ref"],"all_five_roles_verified":True}
