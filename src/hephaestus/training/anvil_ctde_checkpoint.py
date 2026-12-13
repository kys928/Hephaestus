"""Private immutable specialist/critic checkpoints. No registry promotion."""
from hashlib import sha256
from pathlib import Path
import os,json,tempfile,shutil
from concurrent.futures import ThreadPoolExecutor
from hephaestus.schemas.anvil_ctde import canonical,digest,PolicyIdentity

def _file_hash(path):
    h=sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()

def io_workers():
    cores=len(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else (os.cpu_count() or 1)
    return max(1,min(8,cores-2))

def checkpoint_inventory(path):
    """Read manifest and exact file roster/lengths, without rereading payloads.
    Not a standalone integrity proof; caller must verify bytes at use/export.
    """
    path=Path(path)
    if path.is_symlink() or not path.is_dir():raise ValueError("invalid private checkpoint directory")
    mp=path/"manifest.json"
    if mp.is_symlink() or not mp.is_file():raise PermissionError("checkpoint manifest absent or linked")
    manifest=json.loads(mp.read_bytes())
    if path.name!="policy-"+digest(manifest)[7:]:raise ValueError("checkpoint manifest identity mismatch")
    actual={}
    for f in path.rglob("*"):
        if f.is_symlink():raise PermissionError("checkpoint contains link")
        if f.is_file() and f!=mp:actual[f.relative_to(path).as_posix()]=f.stat().st_size
    if actual!={n:v["bytes"] for n,v in manifest["files"].items()}:raise ValueError("checkpoint roster or size differs")
    return manifest

def verify_checkpoint(path):
    path=Path(path)
    manifest=checkpoint_inventory(path)
    def verify(item):
        name,expected=item
        if _file_hash(path/name)!=expected["sha256"]:raise ValueError("checkpoint file bytes differ")
    with ThreadPoolExecutor(max_workers=io_workers()) as pool:
        list(pool.map(verify,sorted(manifest["files"].items(),key=lambda x:-x[1]["bytes"])))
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
        sharded=callable(getattr(optimizer,"write_checkpoint",None))
        options={"safe_serialization":True}
        if sharded and hasattr(actor.model,"config"):options["max_shard_size"]="1GB"
        actor.model.save_pretrained(tmp/"model",**options)
        if sharded:optimizer.write_checkpoint(tmp)
        else:torch.save(optimizer.state_dict(),tmp/"optimizer.pt")
        torch.save(torch.random.get_rng_state(),tmp/"cpu_rng.pt")
        if actor.device.type=="cuda":
            torch.save(torch.cuda.get_rng_state(actor.device),tmp/"cuda_rng.pt")
        payload=[]
        for f in sorted(tmp.rglob("*")):
            if f.is_symlink():raise ValueError("unexpected checkpoint link")
            if f.is_file():payload.append(f)
        def seal(f):
            with f.open("rb") as stream:os.fsync(stream.fileno())
            return f.relative_to(tmp).as_posix(),{"bytes":f.stat().st_size,"sha256":_file_hash(f)}
        with ThreadPoolExecutor(max_workers=io_workers()) as pool:
            files=dict(pool.map(seal,sorted(payload,key=lambda f:-f.stat().st_size)))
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
        # Fresh files were hashed and fsynced before atomic publication. Existing
        # target reuse above performs a full verification. No duplicate scan here.
        if checkpoint_inventory(target)!=manifest:raise ValueError("published checkpoint identity differs")
        actor.identity=PolicyIdentity(old.role,ref)
        actor.dirty=False
        return {"policy_ref":ref,"path":str(target),"manifest":manifest}
    finally:
        if tmp.exists():shutil.rmtree(tmp)


class PrivateCheckpointVerifier:
    """Process-local verification reuse for exclusively owned POSIX scratch.
    Never serialize the cache or reuse it across restarts or storage boundaries.
    File identity/size/mtime/ctime changes force a full hash verification.
    Not a defense against a malicious concurrent privileged writer.
    """
    def __init__(self,root):
        self.root=Path(root).resolve(strict=True)
        self._verified={}
    def _snapshot(self,path):
        if path.parent!=self.root or path.resolve(strict=True)!=path:
            raise PermissionError("checkpoint outside private workspace")
        manifest=checkpoint_inventory(path)
        def stamp(f):
            s=f.stat()
            return (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns,s.st_mode)
        return manifest,tuple((n,stamp(path/n)) for n in sorted([*manifest["files"],"manifest.json"]))
    def __call__(self,path):
        path=Path(path)
        manifest,before=self._snapshot(path)
        ref=digest(manifest)
        if self._verified.get(ref)==before:return manifest
        checked=verify_checkpoint(path)
        after_manifest,after=self._snapshot(path)
        if checked!=manifest or after_manifest!=manifest or before!=after:
            raise PermissionError("checkpoint changed during verification")
        self._verified[ref]=after
        return checked
