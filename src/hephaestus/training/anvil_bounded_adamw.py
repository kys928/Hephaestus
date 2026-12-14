"""Bounded host-memory, sharded full-FP32 AdamW for manual Anvil training.

All gradients have already been globally clipped by optimize_role. Each
independent element is updated using PyTorch's native non-fused AdamW
functional kernel, with the original hyperparameters and FP32 moments.
No quantization, LoRA substitution, or change in the training objective.
Only a bounded number of shards are resident; local scratch is not a
second copy of the complete optimizer state.
"""
from concurrent.futures import ThreadPoolExecutor
from math import prod
from pathlib import Path
import json,os,shutil,tempfile
from hephaestus.schemas.anvil_ctde import canonical,digest

GIB=1024**3
MIB=1024**2
CHUNK_BYTES=16*MIB
SHARD_BYTES=128*MIB
WORKER_BYTES=GIB
HOST_RESERVE=8*GIB
PROFILE={"schema":"anvil.bounded-cpu-adamw.v1","dtype":"float32",
    "kernel":"torch.optim._functional.adamw; foreach=False; fused=False",
    "chunk_bytes":CHUNK_BYTES,"shard_weight_bytes":SHARD_BYTES,
    "worker_workspace_budget_bytes":WORKER_BYTES,"maximum_workers":8,
    "state_storage":"local-sharded","host_reserve_bytes":HOST_RESERVE}
PROFILE_REF=digest(PROFILE)

def host_memory():
    info={line.split(":")[0]:int(line.split()[1])*1024 for line in
          Path("/proc/meminfo").read_text().splitlines() if line.split()[-1:]==["kB"]}
    limit=info["MemTotal"];available=info["MemAvailable"]
    group=Path("/sys/fs/cgroup")
    maximum=group/"memory.max"
    if maximum.is_file() and maximum.read_text().strip()!="max":
        limit=min(limit,int(maximum.read_text().strip()))
        current=int((group/"memory.current").read_text().strip())
        stat=dict(line.split() for line in (group/"memory.stat").read_text().splitlines())
        # Inactive file cache is reclaimable. Never count anonymous RAM twice.
        available=min(available,max(0,limit-current+int(stat.get("inactive_file","0"))))
    return limit,available

def available_cores():
    cores=len(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else (os.cpu_count() or 1)
    cpu=Path("/sys/fs/cgroup/cpu.max")
    if cpu.is_file():
        quota,period=cpu.read_text().split()
        if quota!="max":cores=min(cores,max(1,int(quota)//int(period)))
    return max(1,cores)

def worker_count(available,cores,*,maximum=8):
    count=min(maximum,max(1,cores//2),(available-HOST_RESERVE)//WORKER_BYTES)
    if count<1:raise RuntimeError("insufficient reclaimable host memory for one bounded AdamW worker")
    return int(count)

def verification_workers(path):
    """Read-only mmap verification is not a full AdamW update.

    Release clean checkpoint pages first; a shard has at most 256 MiB
    moment payload. Budget 1 GiB per verifier plus 1 GiB reserve.
    Keep the stricter 8 GiB reserve for actual optimizer updates.
    """
    import gc
    gc.collect()
    available=host_memory()[1]
    if available<HOST_RESERVE+WORKER_BYTES:
        for f in Path(path).rglob("*"):
            if f.is_file() and not f.is_symlink():drop_file_cache(f)
        gc.collect()
        available=host_memory()[1]
    count=min(4,max(1,available_cores()//2),(available-GIB)//WORKER_BYTES)
    if count<1:raise RuntimeError("insufficient host memory for bounded checkpoint reader")
    print("ANVIL_CHECKPOINT_VERIFY_WORKERS="+json.dumps({"workers":int(count),
          "available_bytes":available}),flush=True)
    return int(count)

def tiles(shape,cap,prefix=()):
    """Bound logical slice size even for a noncontiguous matrix or gradient."""
    if not shape:
        yield prefix
        return
    if prod(shape)<=cap:
        yield prefix+tuple((0,n) for n in shape)
        return
    tail=prod(shape[1:])
    if tail<=cap:
        rows=max(1,cap//tail)
        for start in range(0,shape[0],rows):
            yield prefix+((start,min(shape[0],start+rows)),)+tuple((0,n) for n in shape[1:])
    else:
        for i in range(shape[0]):
            yield from tiles(shape[1:],cap,prefix+((i,i+1),))

def view(t,ranges):
    return t[tuple(slice(a,b) for a,b in ranges)] if ranges else t

def tile_size(ranges):
    return 4*prod(b-a for a,b in ranges)

def fingerprint(value):
    # Use the same exact tensor fingerprint already used for cold replay.
    from hephaestus.training.anvil_sequential import tensor_fingerprint
    return tensor_fingerprint(value)

def read_state(path):
    import torch
    return torch.load(path,map_location="cpu",weights_only=True,mmap=True)

def drop_file_cache(path):
    # Best-effort eviction of clean local pages; not a correctness dependency.
    if hasattr(os,"posix_fadvise") and hasattr(os,"POSIX_FADV_DONTNEED"):
        with path.open("rb") as f:
            try:os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)
            except OSError:pass

class BoundedCPUAdamW:
    def __init__(self,model,*,scratch,lr=1e-6,betas=(.9,.999),eps=1e-8,weight_decay=.01,
                 chunk_bytes=CHUNK_BYTES,shard_bytes=SHARD_BYTES,max_workers=8,
                 memory_available=None):
        import torch
        named=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
        if not named or any(p.dtype!=torch.float32 or p.numel()==0 for _,p in named):
            raise ValueError("bounded AdamW requires nonempty FP32 trainable parameters")
        if not 4<=chunk_bytes<=CHUNK_BYTES or chunk_bytes%4 or not chunk_bytes<=shard_bytes<=SHARD_BYTES or not 1<=max_workers<=8:
            raise ValueError("bounded AdamW workspace geometry differs")
        self.names=[n for n,_ in named];self.params=[p for _,p in named]
        self.param_groups=[{"params":self.params}]
        self.hyper={"lr":float(lr),"betas":list(betas),"eps":float(eps),"weight_decay":float(weight_decay)}
        if not (self.hyper["lr"]>=0 and self.hyper["eps"]>=0 and self.hyper["weight_decay"]>=0
                and len(betas)==2 and all(0<=b<1 for b in betas)):
            raise ValueError("invalid AdamW hyperparameters")
        self.scratch=Path(scratch).resolve();self.scratch.mkdir(parents=True,exist_ok=True)
        self.layout=[];current=[];size=0
        for index,p in enumerate(self.params):
            for ranges in tiles(tuple(p.shape),chunk_bytes//4):
                n=tile_size(ranges)
                if n>chunk_bytes:raise AssertionError("unbounded optimizer tile")
                if current and size+n>shard_bytes:
                    self.layout.append(current);current=[];size=0
                current.append([index,[list(pair) for pair in ranges]])
                size+=n
        if current:self.layout.append(current)
        self.max_workers=max_workers;self.memory_available=memory_available or (lambda:host_memory()[1])
        self._source=None;self._owned=None;self._index=None
        self.changed_parameters=0;self.workers_used=0

    def zero_grad(self,set_to_none=True):
        for p in self.params:
            if set_to_none:p.grad=None
            elif p.grad is not None:p.grad.zero_()

    def _binding(self):
        return {"schema":"anvil.bounded-adamw-checkpoint.v1","profile_ref":PROFILE_REF,
            "names":self.names,"shapes":[list(p.shape) for p in self.params],
            "hyperparameters":self.hyper,"layout":self.layout}

    @staticmethod
    def _shard_path(root,i):
        return Path(root)/f"state-{i:05d}.pt"

    @staticmethod
    def _validate_shard(state,layout):
        import torch
        if not isinstance(state,dict):raise ValueError("invalid optimizer shard")
        for key,row in state.items():
            if type(key) is not int or not 0<=key<len(layout) or set(row)!={"step","exp_avg","exp_avg_sq"}:
                raise ValueError("invalid optimizer tile state")
            shape=tuple(b-a for a,b in layout[key][1])
            for name in ("exp_avg","exp_avg_sq"):
                t=row[name]
                if not isinstance(t,torch.Tensor) or t.dtype!=torch.float32 or tuple(t.shape)!=shape or t.device.type!="cpu":
                    raise ValueError("optimizer moment shape or dtype differs")
            step=row["step"]
            if not isinstance(step,torch.Tensor) or step.dtype!=torch.float32 or step.ndim!=0 or not float(step).is_integer() or float(step)<1:
                raise ValueError("optimizer step state differs")
        return sum(t.numel()*t.element_size() for row in state.values() for t in row.values())

    @classmethod
    def _read_index(cls,root):
        root=Path(root)
        raw=(root/"index.json").read_bytes();doc=json.loads(raw)
        if canonical(doc)!=raw or doc.get("schema")!="anvil.bounded-adamw-checkpoint.v1" or doc.get("profile_ref")!=PROFILE_REF:
            raise PermissionError("optimizer index differs")
        expected={"index.json",*(cls._shard_path(root,i).name for i in range(len(doc["layout"])))}
        if {p.name for p in root.iterdir()}!=expected or any(p.is_symlink() or not p.is_file() for p in root.iterdir()):
            raise PermissionError("optimizer shard roster differs")
        if len(doc["shards"])!=len(doc["layout"]):raise PermissionError("optimizer index incomplete")
        return doc

    @classmethod
    def verify_checkpoint(cls,path):
        root=Path(path)/"optimizer-shards"
        doc=cls._read_index(root)
        def verify(i):
            state=read_state(cls._shard_path(root,i))
            result={"fingerprint":fingerprint(state),"bytes":cls._validate_shard(state,doc["layout"][i])}
            if result!=doc["shards"][i]:raise ValueError("optimizer shard tensor fingerprint differs")
            del state
            drop_file_cache(cls._shard_path(root,i))
        # mmap permits streaming reads; cap concurrent mapped working sets.
        count=verification_workers(path)
        with ThreadPoolExecutor(max_workers=count) as pool:list(pool.map(verify,range(len(doc["layout"]))))
        return digest(doc)

    def load_checkpoint(self,path):
        source=Path(path)/"optimizer-shards";doc=self._read_index(source)
        if any(doc.get(k)!=v for k,v in self._binding().items()):
            raise PermissionError("restored optimizer parameter geometry or hyperparameters differ")
        self.verify_checkpoint(path)
        self._source=source;self._index=doc

    def _update_shard(self,job):
        import torch
        from torch.optim._functional import adamw
        index,dest=job
        layout=self.layout[index]
        prior=read_state(self._shard_path(self._source,index)) if self._source else {}
        new={};changed=0
        with torch.no_grad():
            for j,(param_index,ranges) in enumerate(layout):
                p=self.params[param_index]
                if p.grad is None:
                    if j in prior:new[j]=prior[j]
                    continue
                pv=view(p.detach(),ranges);gv=view(p.grad.detach(),ranges)
                w=pv.to(device="cpu",copy=True).contiguous()
                grad=gv.to(device="cpu",copy=True).contiguous()
                before=w.clone()
                if j in prior:
                    row={k:v.clone() for k,v in prior[j].items()}
                else:
                    row={"step":torch.zeros((),dtype=torch.float32),
                         "exp_avg":torch.zeros_like(w),"exp_avg_sq":torch.zeros_like(w)}
                adamw([w],[grad],[row["exp_avg"]],[row["exp_avg_sq"]],[],[row["step"]],
                      foreach=False,fused=False,capturable=False,differentiable=False,
                      amsgrad=False,has_complex=False,maximize=False,
                      beta1=self.hyper["betas"][0],beta2=self.hyper["betas"][1],
                      lr=self.hyper["lr"],weight_decay=self.hyper["weight_decay"],eps=self.hyper["eps"])
                if not bool(torch.isfinite(w).all()):raise FloatingPointError("nonfinite bounded AdamW update")
                changed+=int(torch.count_nonzero(before!=w))
                pv.copy_(w,non_blocking=False)
                new[j]=row
                del w,grad,before
        summary={"fingerprint":fingerprint(new),"bytes":self._validate_shard(new,layout)}
        path=self._shard_path(dest,index)
        torch.save(new,path)
        with path.open("rb") as stream:os.fsync(stream.fileno())
        del new,prior
        drop_file_cache(path)
        if self._source:drop_file_cache(self._shard_path(self._source,index))
        return summary,changed

    def step(self):
        import torch
        # The existing training path clips ALL GPU gradients before this call.
        if any(p.grad is not None and (p.grad.is_sparse or p.grad.dtype!=torch.float32 or p.grad.shape!=p.shape)
               for p in self.params):raise ValueError("unsupported AdamW gradient")
        self.changed_parameters=0
        count=worker_count(self.memory_available(),available_cores(),maximum=self.max_workers)
        self.workers_used=min(count,len(self.layout))
        dest=Path(tempfile.mkdtemp(prefix=".bounded-adamw-",dir=self.scratch))
        print("ANVIL_CPU_ADAMW_WORKERS="+json.dumps({"workers":self.workers_used,
              "shards":len(self.layout),"workspace_budget_bytes":self.workers_used*WORKER_BYTES}),flush=True)
        previous_threads=torch.get_num_threads()
        from time import monotonic
        started=monotonic()
        devices={p.device for p in self.params if p.device.type=="cuda"}
        try:
            # Establish the main-thread gradient/worker handoff explicitly.
            for device in devices:torch.cuda.synchronize(device)
            # One intra-op thread per worker avoids multiplying CPU teams.
            torch.set_num_threads(1)
            summaries=[]
            with ThreadPoolExecutor(max_workers=self.workers_used) as pool:
                for i,(summary,changed) in enumerate(pool.map(self._update_shard,((i,dest) for i in range(len(self.layout)))),1):
                    summaries.append(summary);self.changed_parameters+=changed
                    if i==len(self.layout) or i%16==0:print(f"ANVIL_CPU_ADAMW_SHARDS={i}/{len(self.layout)}",flush=True)
            for device in devices:torch.cuda.synchronize(device)
            if not self.changed_parameters:raise RuntimeError("no actual specialist parameter changed")
            doc={**self._binding(),"shards":summaries}
            (dest/"index.json").write_bytes(canonical(doc))
            previous=self._owned
            self._source=dest;self._owned=dest;self._index=doc
            if previous is not None:shutil.rmtree(previous)
            for p in self.params:p.grad=None
            group=Path("/sys/fs/cgroup")
            observed={name:int((group/name).read_text().strip()) for name in ("memory.current","memory.peak") if (group/name).is_file()}
            print("ANVIL_CPU_ADAMW_COMPLETE="+json.dumps({"seconds":round(monotonic()-started,3),
                  "changed_parameters":self.changed_parameters,"moment_tensor_bytes":self.moment_bytes(),
                  "workers":self.workers_used,"cgroup_observed_bytes":observed}),flush=True)
        except BaseException:
            # A partially mutated in-memory actor is never published.
            shutil.rmtree(dest)
            raise
        finally:torch.set_num_threads(previous_threads)

    def moment_bytes(self):
        return sum(row["bytes"] for row in self._index["shards"]) if self._index else 0

    def checkpoint_fingerprint(self):
        if self._index is None:raise RuntimeError("no actual optimizer state")
        return digest(self._index)

    def write_checkpoint(self,path):
        if self._index is None or self._source is None:raise RuntimeError("missing optimizer state")
        dest=Path(path)/"optimizer-shards";dest.mkdir()
        # Same private POSIX scratch filesystem: hardlink, not another 66 GB copy.
        for f in self._source.iterdir():
            if f.is_symlink() or not f.is_file():raise PermissionError("invalid optimizer source")
            os.link(f,dest/f.name)

    def close(self):
        if self._owned is not None:
            shutil.rmtree(self._owned)
            self._owned=None
        self._source=None
