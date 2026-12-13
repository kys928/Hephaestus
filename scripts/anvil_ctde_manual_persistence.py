"""Checkpoint readback/restore for an explicitly retained manual run."""
from pathlib import Path
from hephaestus.schemas.anvil_ctde import digest
from hephaestus.training.anvil_ctde_checkpoint import checkpoint_inventory
from anvil_ctde_sequential_export import hash_file,parallel_transfer,safe_relative

def progress(**row):
    if row["files"]==row["total_files"]:print("ANVIL_CHECKPOINT_TRANSFER="+str(row),flush=True)

class ManualCheckpointStore:
    def __init__(self,root,destination,maximum_bytes,deadline=None):
        self.root=Path(root);self.destination=Path(destination);self.maximum_bytes=maximum_bytes;self.deadline=deadline
        if self.destination.is_symlink() or (self.destination/"population.json").exists():
            raise PermissionError("published or linked manual destination")
        self.destination.mkdir(parents=True,exist_ok=True)

    def files(self,base,identity):
        path=base/"weights"/("policy-"+identity.checkpoint_ref[7:])
        manifest=checkpoint_inventory(path)
        if digest(manifest)!=identity.checkpoint_ref or manifest["role"]!=identity.role:
            raise PermissionError("manual checkpoint identity differs")
        result={(path/safe_relative(n)).relative_to(base).as_posix():item for n,item in manifest["files"].items()}
        result[(path/"manifest.json").relative_to(base).as_posix()]=hash_file(path/"manifest.json")
        return result

    def retain(self,identity):
        files=self.files(self.root,identity)
        weights=self.destination/"weights"
        existing=sum(p.stat().st_size for p in weights.rglob("*") if p.is_file()) if weights.exists() else 0
        new=sum(v["bytes"] for n,v in files.items() if not (self.destination/n).exists())
        if existing+new>self.maximum_bytes:raise PermissionError("retained checkpoint byte ceiling")
        parallel_transfer(self.root,self.destination,files,deadline=self.deadline,
            progress=progress,resume_existing=True)

    def restore(self,identity):
        files=self.files(self.destination,identity)
        parallel_transfer(self.destination,self.root,files,deadline=self.deadline,
            progress=progress,resume_existing=True)
