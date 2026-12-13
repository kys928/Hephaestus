"""Bounded original-model staging. Public HF payloads only, never overwrite a source.

Use on host-local scratch; persistent Global Volume writes are deliberately
not part of this helper. Every downloaded byte is bound to the committed
five-model manifest before it is admitted to a model loader.
"""
from pathlib import Path
from urllib.request import urlopen
from shutil import disk_usage
import os,json,re
from hashlib import sha256
from anvil_stage_priority_models import open_regular,check_stream,validate_offline_index
from hephaestus.schemas.anvil_ctde import ROLES,digest

MISSING=("controller","evaluator","judge")
MAX_BYTES=32_101_346_632
PRIORITY_DIR="anvil-priority-models-v1-d5193ac0f3c77d20"

def stage_missing(manifest,cache,*,download=urlopen):
    cache=Path(cache)
    if cache.resolve()!=cache or set(manifest)!=set(ROLES):
        raise PermissionError("canonical five-role staging root required")
    total=sum(sum(x["bytes"] for x in manifest[r]["files"].values()) for r in MISSING)
    if total!=MAX_BYTES:
        raise PermissionError("exact three-model transfer budget differs")
    if disk_usage(cache.parent).free<total+1_000_000_000:
        raise RuntimeError("insufficient scratch for exact public model payloads")
    cache.mkdir(mode=0o700,parents=True,exist_ok=True)
    for role in MISSING:
        entry=manifest[role]
        if not re.fullmatch(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+",entry["model_id"]) or not re.fullmatch(r"[a-f0-9]{40}",entry["revision"]):
            raise ValueError("invalid pinned model identity")
        snapshot=cache/("models--"+entry["model_id"].replace("/","--"))/"snapshots"/entry["revision"]
        snapshot.mkdir(parents=True,exist_ok=True)
        if snapshot.resolve()!=snapshot:
            raise PermissionError("snapshot path traverses link")
        for name,item in sorted(entry["files"].items()):
            if Path(name).name!=name or name.startswith(".") or not re.fullmatch(r"[A-Za-z0-9._-]+",name):
                raise ValueError("invalid model member")
            target=snapshot/name
            if target.exists() or target.is_symlink():
                with open_regular(target,item["bytes"]) as stream:
                    check_stream(stream,item)
                continue
            partial=snapshot/("."+name+".partial")
            # An incomplete previous transfer is not silently replaced.
            url=f"https://huggingface.co/{entry['model_id']}/resolve/{entry['revision']}/{name}"
            with download(url,timeout=60) as source,partial.open("xb") as dest:
                if getattr(source,"status",200)!=200:
                    raise RuntimeError("model transfer returned unexpected HTTP status")
                check_stream(source,item,dest)
                if source.read(1):raise ValueError("model payload exceeded pinned length")
                dest.flush();os.fsync(dest.fileno())
            # Destination must still be absent; no overwrite.
            os.link(partial,target,follow_symlinks=False)
            partial.unlink()
            with open_regular(target,item["bytes"]) as stream:
                check_stream(stream,item)
            print("CTDE_STAGE_FILE="+json.dumps({"role":role,"file":name,"bytes":item["bytes"],"sha256":item["sha256"]}),flush=True)
        validate_offline_index(snapshot,entry["files"])
    return {"schema":"anvil.ctde-local-staging.v1","model_manifest_ref":digest(manifest),
            "roles":list(MISSING),"payload_bytes":total,"all_bytes_verified":True}


def stage_cached_population(manifest,cache,*,volume,deadline,progress=lambda **_:None,workers=8):
    """One bounded fresh copy of the complete pinned population from Global.
    No internet download; hashes calculated during the copy. Private local
    snapshots are the only paths admitted to the sequential loader.
    """
    from concurrent.futures import ThreadPoolExecutor,as_completed
    from datetime import datetime,timezone
    from threading import Lock,Event
    from time import monotonic
    from anvil_ctde_active_cache import historical_acquisition,ACQUIRED_PREFIX
    from anvil_ctde_cache_preflight import ACQUIRED_REF
    if digest(manifest)!=ACQUIRED_REF or set(manifest)!=set(ROLES):
        raise PermissionError("five-role manifest differs")
    historical_acquisition(volume)
    return _copy_cached_population(manifest,cache,volume=volume,deadline=deadline,progress=progress,
        workers=workers,expected_bytes=57_704_195_176,expected_files=60)


def _copy_cached_population(manifest,cache,*,volume,deadline,progress,workers,expected_bytes,expected_files):
    from concurrent.futures import ThreadPoolExecutor,as_completed
    from datetime import datetime,timezone
    from threading import Lock,Event
    from time import monotonic
    from anvil_ctde_active_cache import ACQUIRED_PREFIX
    cache=Path(cache)
    if cache.resolve()!=cache or cache.is_relative_to(volume.mount_path):
        raise PermissionError("private local cache required")
    total=sum(item["bytes"] for entry in manifest.values() for item in entry["files"].values())
    if total!=expected_bytes or disk_usage(cache.parent).free<total:
        raise RuntimeError("five-role staging bytes or scratch differs")
    cache.mkdir(mode=0o700,exist_ok=False)
    tasks=[];snapshots={}
    for role,entry in manifest.items():
        relative=Path("models--"+entry["model_id"].replace("/","--"))/"snapshots"/entry["revision"]
        source=volume.mount_path/(ACQUIRED_PREFIX if role in MISSING else PRIORITY_DIR)/relative
        destination=cache/relative
        if source.resolve(strict=True)!=source:raise PermissionError("cached snapshot path differs")
        destination.mkdir(parents=True,mode=0o700,exist_ok=False)
        snapshots[role]=(destination,entry["files"])
        for name,item in entry["files"].items():
            if Path(name).name!=name:raise ValueError("invalid model member")
            tasks.append((source/name,destination/name,item))
    cores=len(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else (os.cpu_count() or 1)
    if type(workers) is not int or not 1<=workers<=8:raise ValueError("worker count outside scope")
    workers=max(1,min(workers,max(1,cores-2)))
    lock=Lock();stop=Event();done=0;files=0;start=monotonic();last=start-1
    def report(force=False):
        nonlocal last
        now=monotonic()
        if force or now-last>=1:
            progress(done=done,total=total,files=files,total_files=len(tasks),workers=workers,
                     bytes_per_second=round(done/max(.001,now-start)))
            last=now
    def copy(task):
        nonlocal done,files
        src,dst,item=task;remaining=item["bytes"];h=sha256()
        with open_regular(src,remaining) as inp,dst.open("xb") as out:
            while remaining:
                if stop.is_set() or deadline is not None and datetime.now(timezone.utc)>=deadline:raise TimeoutError("population staging deadline")
                block=inp.read(min(remaining,8<<20))
                if not block:raise ValueError("model payload truncated")
                h.update(block);out.write(block);remaining-=len(block)
                with lock:done+=len(block);report()
            if h.hexdigest()!=item["sha256"]:raise ValueError("model payload differs from manifest")
        if dst.stat().st_size!=item["bytes"]:raise ValueError("staged size differs")
        dst.chmod(0o400)
        with lock:files+=1;report(True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(copy,t) for t in sorted(tasks,key=lambda t:-t[2]["bytes"])]
        try:
            for future in as_completed(futures):future.result()
        except BaseException:
            stop.set()
            for future in futures:future.cancel()
            raise
    for snapshot,items in snapshots.values():validate_offline_index(snapshot,items)
    if done!=total or files!=expected_files:raise ValueError("population copy incomplete")
    return {"schema":"anvil.ctde-population-staging.v1","model_manifest_ref":digest(manifest),
        "roles":sorted(ROLES),"payload_bytes":done,"files":files,"workers":workers,
        "source_sha256_verified_during_copy":True,"local_index_verified":True,
        "local_independent_full_readback":False,"seconds":round(monotonic()-start,3)}
