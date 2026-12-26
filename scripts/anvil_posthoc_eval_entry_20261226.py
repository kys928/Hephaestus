"""Evaluation subprocess entry; only on an independently supervised Pod.

External gateway must deliver pinned files and an admitted scope. Run this
in a private mount namespace: bind Global onto itself, then remount that bind
read-only. A missing namespace/capability or read-only flag fails closed.
No provider credentials or training.
"""
import argparse,json,os
from pathlib import Path
from datetime import datetime,timezone
from hashlib import sha256
from anvil_posthoc_eval_worker_20261226 import evaluate_first_pair
from hephaestus.schemas.anvil_ctde import canonical,digest

def run(root,deadline):
    if deadline.tzinfo is None or deadline<=datetime.now(timezone.utc):
        raise PermissionError("expired evaluation worker lease")
    root=Path(root)
    if root.resolve()!=root or root.stat().st_mode&0o077:
        raise PermissionError("private scratch required")
    evidence=root/"evidence"
    evidence.mkdir(mode=0o700,exist_ok=False)
    def live():return datetime.now(timezone.utc)<deadline
    def retain(packet):
        if packet["row_ref"]!=digest(packet["row"]):raise PermissionError("row digest differs")
        raw=canonical(packet)
        if len(raw)>32*1024*1024:raise ValueError("row exceeds private evidence bound")
        name=packet["row_ref"][7:]+".json"
        p=evidence/name
        with p.open("xb") as f:f.write(raw);f.flush();os.fsync(f.fileno())
        if p.read_bytes()!=raw:raise RuntimeError("retained row readback differs")
        fd=os.open(evidence,os.O_RDONLY|os.O_DIRECTORY)
        try:os.fsync(fd)
        finally:os.close(fd)
        print("ANVIL_EVAL_ROW="+name,flush=True)
        return True
    result=evaluate_first_pair(root,deadline,lease_valid=live,retain_row=retain)
    data=canonical(result)
    with (evidence/"result.json").open("xb") as f:f.write(data);f.flush();os.fsync(f.fileno())
    print("ANVIL_EVAL_RESULT="+sha256(data).hexdigest(),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",required=True)
    p.add_argument("--deadline",required=True)
    x=p.parse_args()
    try:run(x.root,datetime.fromisoformat(x.deadline))
    except Exception as exc:
        print("ANVIL_EVAL_EXCEPTION="+type(exc).__name__,flush=True)
        raise SystemExit(1) from None
