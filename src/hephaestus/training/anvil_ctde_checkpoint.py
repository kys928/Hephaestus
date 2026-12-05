"""Private immutable specialist/critic checkpoints. No registry promotion."""
from hashlib import sha256
from pathlib import Path
import os,json,tempfile,shutil
from hephaestus.schemas.anvil_ctde import canonical,digest,PolicyIdentity

def _file_hash(path):
    h=sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()

def verify_checkpoint(path):
    path=Path(path)
    if path.is_symlink() or not path.is_dir():raise ValueError("invalid private checkpoint directory")
    manifest=json.loads((path/"manifest.json").read_bytes())
    if path.name!="policy-"+digest(manifest)[7:]:raise ValueError("checkpoint manifest identity mismatch")
    actual={}
    for f in path.rglob("*"):
        if f.is_symlink():raise PermissionError("checkpoint contains link")
        if f.is_file() and f!=path/"manifest.json":
            actual[f.relative_to(path).as_posix()]={"bytes":f.stat().st_size,"sha256":_file_hash(f)}
    if actual!=manifest["files"]:raise ValueError("checkpoint file bytes differ")
    return manifest

def save_role_checkpoint(root,actor,optimizer,update_receipt,*,reuse_identical=False):
    import torch
    root=Path(root).resolve()
    root.mkdir(parents=True,exist_ok=True)
    old=actor.identity
    if update_receipt["old_policy_ref"]!=old.checkpoint_ref or update_receipt["role"]!=old.role:
        raise ValueError("optimizer update identity mismatch")
    tmp=Path(tempfile.mkdtemp(prefix=".role-update-",dir=root))
    try:
        # PEFT saves selected adapter; merged full mode saves independent
        # complete weights. Never save into the certified model cache.
        actor.model.save_pretrained(tmp/"model",safe_serialization=True)
        torch.save(optimizer.state_dict(),tmp/"optimizer.pt")
        torch.save(torch.random.get_rng_state(),tmp/"cpu_rng.pt")
        if actor.device.type=="cuda":
            torch.save(torch.cuda.get_rng_state(actor.device),tmp/"cuda_rng.pt")
        files={}
        for f in sorted(tmp.rglob("*")):
            if f.is_symlink():raise ValueError("unexpected checkpoint link")
            if f.is_file():
                files[f.relative_to(tmp).as_posix()]={"bytes":f.stat().st_size,"sha256":_file_hash(f)}
                with f.open("rb") as stream:os.fsync(stream.fileno())
        manifest={"schema":"anvil.ctde-role-checkpoint.v1","role":old.role,
                  "parent_policy_ref":old.checkpoint_ref,"optimizer_receipt":update_receipt,
                  "files":files,"production_promotion_authorized":False}
        ref=digest(manifest)
        with (tmp/"manifest.json").open("xb") as f:
            f.write(canonical(manifest));f.flush();os.fsync(f.fileno())
        target=root/("policy-"+ref[7:])
        if target.exists():
            if not reuse_identical or verify_checkpoint(target)!=manifest:
                raise FileExistsError("immutable checkpoint already exists")
        else:
            for directory in sorted([tmp,*[p for p in tmp.rglob("*") if p.is_dir()]],key=lambda p:-len(p.parts)):
                fd=os.open(directory,os.O_RDONLY|os.O_DIRECTORY)
                try:os.fsync(fd)
                finally:os.close(fd)
            tmp.rename(target)
            fd=os.open(root,os.O_RDONLY|os.O_DIRECTORY)
            try:os.fsync(fd)
            finally:os.close(fd)
        verify_checkpoint(target)
        actor.identity=PolicyIdentity(old.role,ref)
        actor.dirty=False
        return {"policy_ref":ref,"path":str(target),"manifest":manifest}
    finally:
        if tmp.exists():shutil.rmtree(tmp)
