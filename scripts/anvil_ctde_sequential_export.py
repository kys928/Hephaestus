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
from hephaestus.training.anvil_ctde_checkpoint import checkpoint_inventory,io_workers
from concurrent.futures import ThreadPoolExecutor,as_completed
from threading import Lock,Event
from time import monotonic
from datetime import datetime,timezone

def hash_file(path,*,progress=lambda n:None,check=lambda:None):
    if path.is_symlink() or not path.is_file():raise PermissionError("nonregular artifact")
    h=sha256();n=0
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(8<<20),b""):
            check();h.update(chunk);n+=len(chunk);progress(len(chunk))
    return {"bytes":n,"sha256":h.hexdigest()}

def safe_relative(name):
    p=PurePosixPath(name)
    if p.is_absolute() or not p.parts or any(x in (".","..") for x in p.parts) or "\\" in name:
        raise PermissionError("invalid export member")
    return p

def copy_verified(src,dst,item,*,copied=lambda n:None,readback=lambda n:None,check=lambda:None):
    if src.is_symlink() or not src.is_file():raise PermissionError("nonregular source")
    if dst.exists() or dst.is_symlink():raise FileExistsError("immutable destination already exists")
    dst.parent.mkdir(parents=True,exist_ok=True)
    h=sha256();n=0
    with src.open("rb") as inp,dst.open("xb") as out:
        for chunk in iter(lambda:inp.read(8<<20),b""):
            check();n+=len(chunk)
            if n>item["bytes"]:raise ValueError("export length exceeds commitment")
            h.update(chunk);out.write(chunk);copied(len(chunk))
    if {"bytes":n,"sha256":h.hexdigest()}!=item or hash_file(dst,progress=readback,check=check)!=item:
        raise ValueError("checkpoint export readback differs")

def read_export_manifest(destination,expected_ref):
    destination=Path(destination)
    path=destination/"population.json"
    if path.is_symlink():raise PermissionError("linked export manifest")
    raw=path.read_bytes()
    doc=json.loads(raw)
    if canonical(doc)!=raw or digest(doc)!=expected_ref or doc["schema"]!="anvil.ctde-population-export.v1":
        raise PermissionError("population export commitment differs")
    if sum(x["bytes"] for x in doc["files"].values())!=doc["total_bytes"]:
        raise ValueError("export byte accounting differs")
    for name,item in doc["files"].items():
        p=destination/safe_relative(name)
        if p.resolve()!=p or not p.is_file() or p.stat().st_size!=item["bytes"]:
            raise ValueError("export member roster or size differs")
    return doc

def verify_export(destination,expected_ref):
    destination=Path(destination)
    doc=read_export_manifest(destination,expected_ref)
    def verify(pair):
        name,item=pair
        if hash_file(destination/safe_relative(name))!=item:raise ValueError("export member differs")
    with ThreadPoolExecutor(max_workers=io_workers()) as pool:
        list(pool.map(verify,sorted(doc["files"].items(),key=lambda x:-x[1]["bytes"])))
    return doc

def parallel_transfer(source,destination,files,*,workers=None,deadline=None,progress=lambda **_:None,restore=False,resume_existing=False):
    """One source pass plus one destination readback per file, bounded workers.
    Publication is owned by the caller and only follows every successful future.
    """
    source=Path(source);destination=Path(destination)
    count=io_workers() if workers is None else workers
    if type(count) is not int or not 1<=count<=8:raise ValueError("transfer worker bound")
    total=sum(item["bytes"] for item in files.values())
    lock=Lock();stop=Event();done=0;verified=0;finished=0;start=monotonic();last=start-1
    def check():
        if stop.is_set() or deadline is not None and datetime.now(timezone.utc)>=deadline:
            raise TimeoutError("checkpoint transfer deadline")
    def report(force=False):
        nonlocal last
        at=monotonic()
        if force or at-last>=1:
            progress(done=done+verified,total=2*total,files=finished,total_files=len(files),
                     workers=count,bytes_per_second=round((done+verified)/max(.001,at-start)))
            last=at
    def on_copy(n):
        nonlocal done
        with lock:done+=n;report()
    def on_verify(n):
        nonlocal verified
        with lock:verified+=n;report()
    def transfer(pair):
        nonlocal finished
        name,item=pair;check()
        rel=safe_relative(name)
        target=destination/("state.sqlite" if restore and name=="export-state.sqlite" else rel)
        if resume_existing and target.exists():
            if hash_file(source/rel,progress=on_copy,check=check)!=item or hash_file(target,progress=on_verify,check=check)!=item:
                raise PermissionError("existing recovery member differs; preserve for inspection")
        else:copy_verified(source/rel,target,item,copied=on_copy,readback=on_verify,check=check)
        with lock:finished+=1;report(True)
    with ThreadPoolExecutor(max_workers=count) as pool:
        futures=[pool.submit(transfer,pair) for pair in sorted(files.items(),key=lambda x:-x[1]["bytes"])]
        try:
            for future in as_completed(futures):future.result()
        except BaseException:
            stop.set()
            for future in futures:future.cancel()
            raise
    if done!=total or verified!=total or finished!=len(files):raise ValueError("transfer incomplete")
    check()
    return {"workers":count,"source_bytes_read":done,"destination_bytes_read":verified,
            "files":finished,"seconds":round(monotonic()-start,3)}

def export_population(*,root,journal,frontier_ref,destination,maximum_bytes,deadline=None,progress=lambda **_:None,resume_existing=False):
    root=Path(root).resolve(strict=True)
    destination=Path(destination)
    if (destination.resolve()!=destination or destination.is_relative_to(root) or root.is_relative_to(destination)
            or (destination.exists() and not resume_existing) or destination.is_symlink() or type(maximum_bytes) is not int or maximum_bytes<=0):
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
            manifest=checkpoint_inventory(path)
            if manifest["role"]!=role or digest(manifest)!=ref:
                raise PermissionError("checkpoint role or identity differs")
            # Use committed SHA-256 values; source bytes are checked during transfer.
            for name,item in manifest["files"].items():
                files[(path/safe_relative(name)).relative_to(root).as_posix()]=item
            files[(path/"manifest.json").relative_to(root).as_posix()]=hash_file(path/"manifest.json")
        # This is deliberately one-round-only until historical archive export is qualified.
        if frontier["next_epoch"]!=1 or any(frontier["archive"][r]!=[frontier["current"][r]] for r in ROLES):
            raise PermissionError("only one-round export qualified by this contract")
        snapshot=root/"export-state.sqlite"
        journal.repository.snapshot_to(snapshot)
        files[snapshot.name]=hash_file(snapshot)
        for f in (root/"objects").rglob("*"):
            if f.is_symlink():raise PermissionError("artifact store link")
            if f.is_file():
                if not re.fullmatch(r"[a-f0-9]{64}",f.name):raise ValueError("content-addressed evidence differs")
                item={"bytes":f.stat().st_size,"sha256":f.name}
                files[f.relative_to(root).as_posix()]=item
        total=sum(x["bytes"] for x in files.values())
        if total>maximum_bytes:raise PermissionError("persistent artifact byte ceiling exceeded")
        destination.mkdir(parents=True,exist_ok=resume_existing)
        if resume_existing:
            if (destination/"population.json").exists():raise PermissionError("population already published")
            if any(f.is_symlink() or f.is_file() and f.relative_to(destination).as_posix() not in files for f in destination.rglob("*")):
                raise PermissionError("unexpected existing export member")
        transfer=parallel_transfer(root,destination,files,deadline=deadline,progress=progress,resume_existing=resume_existing)
        doc={"schema":"anvil.ctde-population-export.v1","frontier_ref":frontier_ref,
            "campaign_id":frontier["campaign_id"],"current":frontier["current"],
            "files":files,"total_bytes":total,"maximum_bytes":maximum_bytes,
            "production_promotion_authorized":False}
        raw=canonical(doc);ref=digest(doc)
        with (destination/"population.json").open("xb") as out:out.write(raw)
        # Each destination payload was read back once before publication.
        if read_export_manifest(destination,ref)!=doc:raise ValueError("export verification failed")
        return {"population_export_ref":ref,"total_bytes":total,"readback_verified":True,
                "destination":str(destination),"frontier_ref":frontier_ref,"transfer":transfer}

def restore_population(source,expected_ref,destination):
    """Cold copy from immutable export into a new private POSIX work directory."""
    source=Path(source).resolve(strict=True)
    destination=Path(destination)
    if destination.resolve()!=destination or destination.exists() or destination.is_relative_to(source) or source.is_relative_to(destination):
        raise PermissionError("fresh isolated restore destination required")
    doc=read_export_manifest(source,expected_ref)
    destination.mkdir(parents=True,mode=0o700,exist_ok=False)
    parallel_transfer(source,destination,doc["files"],restore=True)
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
        manifest=checkpoint_inventory(destination/"weights"/("policy-"+ref[7:]))
        if manifest["role"]!=role or digest(manifest)!=ref:raise PermissionError("restored model differs")
    return {"frontier_ref":doc["frontier_ref"],"all_five_roles_verified":True}
