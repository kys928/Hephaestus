"""Native AdamW equivalence, bounded parallel workspace and actual cold recovery."""
import json,threading
from pathlib import Path
import pytest
torch=pytest.importorskip("torch")
pytest.importorskip("numpy")
from hephaestus.training import anvil_bounded_adamw as bounded
from hephaestus.training.anvil_bounded_adamw import BoundedCPUAdamW,GIB,worker_count,tiles,view,read_state
from hephaestus.training.anvil_sequential import tensor_fingerprint

@pytest.fixture(autouse=True)
def memory_fixture(monkeypatch):
    # This is a tiny CPU test fixture, NOT a measured 94 GB GPU allocation.
    monkeypatch.setattr(bounded,"host_memory",lambda:(93_999_996_928,80*GIB))
    monkeypatch.setattr(bounded,"available_cores",lambda:16)

class Mixed(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.matrix=torch.nn.Parameter(torch.randn(19,23))
        self.transposed=torch.nn.Parameter(torch.randn(11,7).t())
        self.scalar=torch.nn.Parameter(torch.randn(()))
        self.optional=torch.nn.Parameter(torch.randn(17))

def assert_native_moments(native,optimizer,model):
    named=list(model.parameters())
    for i,layout in enumerate(optimizer.layout):
        shard=read_state(optimizer._shard_path(optimizer._source,i))
        for j,(param_index,ranges) in enumerate(layout):
            state=native.state.get(named[param_index])
            if not state:
                assert j not in shard
                continue
            row=shard[j]
            torch.testing.assert_close(row["step"],state["step"],rtol=0,atol=0)
            for key in ("exp_avg","exp_avg_sq"):
                torch.testing.assert_close(row[key],view(state[key],ranges),rtol=0,atol=0)

def test_parallel_native_adamw_and_sharded_cold_resume(tmp_path):
    torch.manual_seed(77)
    a=Mixed();b=Mixed();b.load_state_dict(a.state_dict())
    hyper=dict(lr=.003,betas=(.87,.98),eps=1e-8,weight_decay=.014)
    native=torch.optim.AdamW(a.parameters(),**hyper,foreach=False,fused=False)
    options=dict(scratch=tmp_path/"work",chunk_bytes=64,shard_bytes=192,max_workers=4,**hyper)
    optimizer=BoundedCPUAdamW(b,**options)
    original=optimizer._update_shard
    lock=threading.Lock();started=[];barrier=threading.Barrier(2,timeout=15)
    def parallel(job):
        with lock:
            started.append(threading.get_ident())
        if job[0]<2:barrier.wait()
        return original(job)
    optimizer._update_shard=parallel
    try:
        for i in range(4):
            native.zero_grad();optimizer.zero_grad()
            for j,(p,q) in enumerate(zip(a.parameters(),b.parameters(),strict=True)):
                if j==3 and i in (0,2):continue
                g=torch.randn_like(p)
                p.grad=g.clone();q.grad=g.clone()
            torch.nn.utils.clip_grad_norm_(list(a.parameters()),.7)
            torch.nn.utils.clip_grad_norm_(list(b.parameters()),.7)
            native.step();optimizer.step()
            for p,q in zip(a.parameters(),b.parameters(),strict=True):
                torch.testing.assert_close(p,q,rtol=0,atol=0)
            assert optimizer.changed_parameters>0
            assert_native_moments(native,optimizer,a)
            if i==0:
                assert len(set(started))>=2 and optimizer.workers_used==4
                dest=tmp_path/"checkpoint";dest.mkdir()
                expected=optimizer.checkpoint_fingerprint()
                old=optimizer._shard_path(optimizer._source,0)
                optimizer.write_checkpoint(dest)
                target=optimizer._shard_path(dest/"optimizer-shards",0)
                assert old.stat().st_ino==target.stat().st_ino
                optimizer.close()
                assert not old.exists() and target.exists()
                assert BoundedCPUAdamW.verify_checkpoint(dest)==expected
                optimizer=BoundedCPUAdamW(b,**options)
                optimizer.load_checkpoint(dest)
                assert optimizer.checkpoint_fingerprint()==expected
    finally:optimizer.close()

def test_shard_corruption_rejected(tmp_path):
    model=torch.nn.Linear(8,3)
    opt=BoundedCPUAdamW(model,scratch=tmp_path/"work",chunk_bytes=32,shard_bytes=64,max_workers=2)
    try:
        model(torch.ones(1,8)).sum().backward()
        opt.step()
        dest=tmp_path/"saved";dest.mkdir();opt.write_checkpoint(dest)
        opt.close()
        path=dest/"optimizer-shards"/"state-00000.pt"
        state=torch.load(path,weights_only=True)
        state[0]["exp_avg"].add_(1)
        torch.save(state,path)
        with pytest.raises(ValueError,match="fingerprint"):BoundedCPUAdamW.verify_checkpoint(dest)
    finally:opt.close()

def test_chunk_layout_and_memory_worker_budget():
    shape=(2,7,13)
    cover=torch.zeros(shape,dtype=torch.int)
    for ranges in tiles(shape,11):
        block=view(cover,ranges)
        assert block.numel()<=11
        block.add_(1)
    assert bool((cover==1).all())
    assert worker_count(80*GIB,16)==8
    assert worker_count(10*GIB,16)==2
    assert worker_count(80*GIB,3)==1
    with pytest.raises(RuntimeError):worker_count(8*GIB,16)

def test_exact_operator_host_limit_admits_only_bounded_path(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    from anvil_ctde_training_memory import memory_plan,admit_memory
    manifest=json.loads((Path(__file__).resolve().parents[1]/"configs/models/anvil_sequential_model_files.json").read_text())
    actual=93_999_996_928
    old=memory_plan(manifest)
    manual=memory_plan(manifest,bounded_optimizer=True)
    assert old["minimum_host_bytes"]==128*GIB
    assert manual["minimum_host_bytes"]==80*GIB
    assert manual["maximum_optimizer_workspace_budget_bytes"]==8*GIB
    assert manual["minimum_free_gpu_bytes"]==old["minimum_free_gpu_bytes"]
    assert admit_memory(manual,actual,95*GIB)["admission_floor_passed"]
    with pytest.raises(RuntimeError):admit_memory(old,actual,95*GIB)
    with pytest.raises(RuntimeError):admit_memory(manual,79*GIB,95*GIB)
