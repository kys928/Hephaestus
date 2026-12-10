"""Stage only the two active original bases. Hash each Global byte as it is copied.

The three unused specialists retain historical acquisition evidence; the receipt
does not certify their present bytes. They must be verified before actual use.
"""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from shutil import disk_usage
from threading import Lock,Event
from datetime import datetime,timezone
import json,os,time
from anvil_stage_priority_models import ROOT,MANIFEST_REF,TOTAL_BYTES,open_regular,validate_offline_index
from anvil_ctde_cache_preflight import ACQUIRED_REF,ACQUIRED_RECEIPT

ACQUIRED_PREFIX="anvil-base-models-v1-8733d63099a99228"
ACTIVE_ROLES=("diagnosis","planner")
RESERVE_BYTES=60*1024**3

def historical_acquisition(volume,manifest_path=None):
    raw=(manifest_path or ROOT/"configs/models/anvil_sequential_model_files.json").read_bytes()
    from hephaestus.schemas.anvil_ctde import digest
    manifest=json.loads(raw)
    if digest(manifest)!=ACQUIRED_REF:raise PermissionError("five-role manifest differs")
    path=volume.mount_path/ACQUIRED_PREFIX/"CACHE_READY.json"
    if path.resolve(strict=True)!=path:raise PermissionError("acquisition receipt path differs")
    with path.open("rb") as stream:receipt=stream.read(65537)
    if len(receipt)>65536 or sha256(receipt).hexdigest()!=ACQUIRED_RECEIPT:
        raise PermissionError("acquisition receipt differs")
    return {"manifest_ref":ACQUIRED_REF,"receipt_sha256":ACQUIRED_RECEIPT,
            "historical_files":34,"historical_bytes":32101346632,
            "verification":"historical_receipt_only","fresh_payload_verification":False,
            "deferred_roles":["controller","evaluator","judge"]}

def stage_active_cache(source,destination,*,deadline,progress=lambda **_:None,manifest_path=None,
                       workers=None,expected_ref=MANIFEST_REF,expected_bytes=TOTAL_BYTES,reserve_bytes=RESERVE_BYTES):
    """Exact source manifest, immutable local snapshots, single Global payload read."""
    source=Path(source);destination=Path(destination)
    raw=(manifest_path or ROOT/"configs/models/anvil_priority_model_files.json").read_bytes()
    if sha256(raw).hexdigest()!=expected_ref:raise PermissionError("priority manifest differs")
    manifest=json.loads(raw)
    if set(manifest)!=set(ACTIVE_ROLES):raise PermissionError("active role scope differs")
    if sum(f["bytes"] for r in manifest.values() for f in r["files"].values())!=expected_bytes:
        raise PermissionError("active bytes differ")
    if source.resolve(strict=True)!=source or destination.resolve()!=destination or destination.is_relative_to(source):
        raise PermissionError("noncanonical or overlapping cache")
    if disk_usage(destination.parent).free<reserve_bytes+expected_bytes:
        raise RuntimeError("local staging and checkpoint scratch insufficient")
    destination.mkdir(mode=0o700,exist_ok=False)
    tasks=[];snapshots={}
    for role,info in manifest.items():
        relative=Path("models--"+info["model_id"].replace("/","--"))/"snapshots"/info["revision"]
        src=source/relative;dst=destination/relative
        if src.resolve(strict=True)!=src:raise PermissionError("active snapshot path differs")
        dst.mkdir(parents=True,mode=0o700,exist_ok=False)
        snapshots[role]=(dst,info["files"])
        for name,item in info["files"].items():
            if Path(name).name!=name:raise ValueError("invalid active file name")
            tasks.append((role,src/name,dst/name,item))
    cores=len(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else (os.cpu_count() or 1)
    count=max(1,min(8,max(1,cores-2),len(tasks))) if workers is None else workers
    if type(count) is not int or not 1<=count<=8:raise ValueError("staging worker bound differs")
    done=0;files=0;lock=Lock();stop=Event();start=time.monotonic();last=start-1
    def report(force=False):
        nonlocal last
        at=time.monotonic()
        if force or at-last>=1:
            progress(done=done,total=expected_bytes,files=files,total_files=len(tasks),workers=count,
                     bytes_per_second=round(done/max(.001,at-start)))
            last=at
    def copy(task):
        nonlocal done,files
        role,src,dst,item=task
        h=sha256();remaining=item["bytes"]
        with open_regular(src,remaining) as stream,dst.open("xb") as target:
            while remaining:
                if stop.is_set() or datetime.now(timezone.utc)>=deadline:raise TimeoutError("active cache staging deadline")
                block=stream.read(min(remaining,8<<20))
                if not block:raise ValueError("active model payload truncated")
                h.update(block);target.write(block);remaining-=len(block)
                with lock:
                    done+=len(block);report()
            if h.hexdigest()!=item["sha256"]:raise ValueError("model payload differs from manifest")
        if dst.stat().st_size!=item["bytes"]:raise ValueError("local staged size differs")
        dst.chmod(0o400)
        with lock:
            files+=1;report(True)
    with ThreadPoolExecutor(max_workers=count) as pool:
        futures=[pool.submit(copy,t) for t in sorted(tasks,key=lambda t:-t[3]["bytes"])]
        from concurrent.futures import as_completed
        try:
            for future in as_completed(futures):future.result()
        except BaseException:
            stop.set()
            for future in futures:future.cancel()
            raise
    for role,(snapshot,items) in snapshots.items():validate_offline_index(snapshot,items)
    if done!=expected_bytes or files!=len(tasks) or disk_usage(destination).free<reserve_bytes:
        raise RuntimeError("local staging scope or checkpoint scratch differs")
    return {"manifest_sha256":expected_ref,"roles":list(ACTIVE_ROLES),"files":files,"bytes":done,
            "source_sha256_verified_during_copy":True,"local_index_verified":True,
            "local_independent_full_readback":False,"workers":count,"seconds":round(time.monotonic()-start,3)}
