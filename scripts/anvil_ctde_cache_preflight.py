"""Private, bounded same-Pod filesystem rendezvous before NCCL initialization.

No external storage writes and no collective while the rank-zero integrity
scan is running. Torchrun supervises worker exit; the enclosing gateway and
off-Pod watchdog retain their existing hard deadlines.
"""
from datetime import datetime,timezone
from pathlib import Path
import json,math,os,re,time

MAX_RECEIPT_BYTES=8192
ACQUIRED_REF="sha256:8733d63099a9922863416cf50ad612cc3c3fcafd63404dc8c931f4cf92a63885"
ACQUIRED_RECEIPT="88e04d9ca49a851424ac92b310a5630d53dff06d42889119b59222b292dcd504"

def publish(path,doc):
    path=Path(path)
    encoded=json.dumps(doc,sort_keys=True,allow_nan=False).encode("utf-8")
    if len(encoded)>MAX_RECEIPT_BYTES:
        raise ValueError("cache preflight receipt exceeds bound")
    temporary=path.with_suffix(".tmp")
    with temporary.open("xb") as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary,path)

def validate_preflight(doc,*,pod,priority_ref,schema="anvil.ctde-cache-preflight.v1"):
    if schema=="anvil.ctde-cache-preflight.v2":
        return validate_active_preflight(doc,pod=pod,priority_ref=priority_ref)
    if schema!="anvil.ctde-cache-preflight.v1":raise ValueError("unknown cache preflight schema")
    if (not isinstance(doc,dict) or set(doc)!={"schema","pod_id","priority_manifest_sha256",
            "priority_verified","acquired_cache","seconds"}
        or doc["schema"]!="anvil.ctde-cache-preflight.v1"
        or not re.fullmatch(r"[A-Za-z0-9]{4,40}",pod)
        or doc["pod_id"]!=pod or doc["priority_manifest_sha256"]!=priority_ref
        or not re.fullmatch(r"[a-f0-9]{64}",priority_ref)
        or doc["priority_verified"] is not True
        or type(doc["seconds"]) not in (int,float) or not math.isfinite(doc["seconds"])
        or not 0<=doc["seconds"]<=3600):
        raise PermissionError("cache preflight identity differs")
    expected={"manifest_ref":ACQUIRED_REF,"files":34,"bytes":32101346632,
              "all_sha256_verified":True,"index_verified":True,"receipt_sha256":ACQUIRED_RECEIPT}
    observed=doc["acquired_cache"]
    if (not isinstance(observed,dict) or observed!=expected
        or observed.get("all_sha256_verified") is not True
        or observed.get("index_verified") is not True
        or type(observed.get("files")) is not int or type(observed.get("bytes")) is not int):
        raise PermissionError("cache preflight acquired integrity evidence differs")
    return doc

def await_preflight(path,*,pod,priority_ref,deadline,schema="anvil.ctde-cache-preflight.v1",now=lambda:datetime.now(timezone.utc),pause=time.sleep):
    if deadline.tzinfo is None:raise ValueError("absolute cache preflight deadline required")
    path=Path(path)
    while now()<deadline:
        if path.is_symlink():raise PermissionError("cache preflight receipt is a link")
        try:
            with path.open("rb") as stream:raw=stream.read(MAX_RECEIPT_BYTES+1)
        except FileNotFoundError:
            pause(min(1,max(0,(deadline-now()).total_seconds())))
            continue
        if len(raw)>MAX_RECEIPT_BYTES:raise PermissionError("cache preflight receipt exceeds bound")
        return validate_preflight(json.loads(raw),pod=pod,priority_ref=priority_ref,schema=schema)
    raise TimeoutError("cache preflight wait deadline reached")


def validate_active_preflight(doc,*,pod,priority_ref):
    """Distinguish current exact active payload admission from historic receipt."""
    if (not isinstance(doc,dict) or set(doc)!={"schema","pod_id","priority_manifest_sha256",
            "active_cache","acquired_cache","seconds"}
        or doc["schema"]!="anvil.ctde-cache-preflight.v2"
        or not re.fullmatch(r"[A-Za-z0-9]{4,40}",pod)
        or doc["pod_id"]!=pod or doc["priority_manifest_sha256"]!=priority_ref
        or not re.fullmatch(r"[a-f0-9]{64}",priority_ref)
        or type(doc["seconds"]) not in (int,float) or not math.isfinite(doc["seconds"])
        or not 0<=doc["seconds"]<=3600):
        raise PermissionError("active cache preflight identity differs")
    expected={"manifest_ref":ACQUIRED_REF,"receipt_sha256":ACQUIRED_RECEIPT,
        "historical_files":34,"historical_bytes":32101346632,
        "verification":"historical_receipt_only","fresh_payload_verification":False,
        "deferred_roles":["controller","evaluator","judge"]}
    acquired=doc["acquired_cache"]
    active=doc["active_cache"]
    if acquired!=expected or acquired["fresh_payload_verification"] is not False:
        raise PermissionError("historical acquisition identity differs")
    if (not isinstance(active,dict) or set(active)!={"manifest_sha256","roles","files","bytes",
          "source_sha256_verified_during_copy","local_index_verified","local_independent_full_readback","workers","seconds"}
        or active["manifest_sha256"]!=priority_ref or active["roles"]!=["diagnosis","planner"]
        or type(active["files"]) is not int or active["files"]!=26
        or type(active["bytes"]) is not int or active["bytes"]!=25602848544
        or active["source_sha256_verified_during_copy"] is not True
        or active["local_index_verified"] is not True
        or active["local_independent_full_readback"] is not False
        or type(active["workers"]) is not int or not 1<=active["workers"]<=8
        or type(active["seconds"]) not in (int,float) or not math.isfinite(active["seconds"])
        or not 0<=active["seconds"]<=doc["seconds"]):
        raise PermissionError("active model staging evidence differs")
    return doc
