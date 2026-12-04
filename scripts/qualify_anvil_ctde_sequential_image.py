"""Exact pinned-image CPU fixture for the sequential worker import and optimizer."""
import json,sys,tempfile
from pathlib import Path
import torch
from hephaestus.training.anvil_sequential import CPUAdamW
from hephaestus.schemas.anvil_ctde import digest
from hephaestus.research.anvil_scenarios import generate
from anvil_ctde_sequential_export import copy_verified,hash_file
from anvil_ctde_effective_environment import inspect
# Import the actual production entry and allocation controller, not an alias.
import anvil_ctde_sequential_worker
import anvil_ctde_sequential_control
from anvil_ctde_sequential_evidence import RETENTION
assert RETENTION["retain_weights"] is False and RETENTION["retain_optimizer"] is False

ROOT=Path(__file__).resolve().parents[1]
def check_placement():
    from decimal import Decimal
    from types import SimpleNamespace
    from anvil_ctde_sequential_control import placement
    from hephaestus.providers.runpod.anvil_ctde_sequential_lease import GPU_SKU
    from hephaestus.providers.runpod.anvil_live_lease import GLOBAL
    class Pricing:
        def _request(self,url,method,body):
            if "/global-volumes/" in url:return {"id":GLOBAL}
            if url.endswith("/datacenters"):
                return [{"id":x} for x in ("US-NC-2","US-NC-3","EU-SE-1","US-PA-1")]
            region=url.split("/datacenters/")[1].split("?")[0]
            stock={"US-NC-2":"NONE","US-NC-3":"LOW","EU-SE-1":"HIGH","US-PA-1":"MEDIUM"}[region]
            return {"id":region,"gpuAvailability":[{"id":GPU_SKU,"availability":stock}]}
        def quote_gpu(self,*,gpu_id,datacenter_id,cloud):
            assert gpu_id==GPU_SKU and cloud=="SECURE"
            return SimpleNamespace(gpu_memory_gb=96,price_usd_per_hour=Decimal("3.00" if datacenter_id=="EU-SE-1" else "2.69"))
        def account(self):
            return SimpleNamespace(autopay_enabled=False,credit_balance_usd=Decimal("6.0"),
                                   already_spending_usd_per_hour=Decimal(".07"))
    assert placement(Pricing())["region"]=="US-PA-1"
    print("CTDE_REGION_POLICY_TEST=passed",flush=True)

def main():
    check_placement()
    report=inspect(Path(sys.argv[1]))
    assert torch.__version__=="2.8.0+cu128" and torch.version.cuda=="12.8"
    assert not torch.cuda.is_available()
    torch.manual_seed(271828);torch.set_num_threads(1)
    native=torch.nn.Linear(8,3);off=torch.nn.Linear(8,3)
    off.load_state_dict(native.state_dict())
    a=torch.optim.AdamW(native.parameters(),lr=.005,foreach=False,fused=False)
    b=CPUAdamW(off,lr=.005)
    for i in range(3):
        data=torch.arange(16,dtype=torch.float32).reshape(2,8)/16+i
        for model,opt in ((native,a),(off,b)):
            opt.zero_grad()
            model(data).square().mean().backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
        for p,q in zip(native.parameters(),off.parameters(),strict=True):
            torch.testing.assert_close(p,q,rtol=0,atol=0)
        if i==1:
            resumed=torch.nn.Linear(8,3)
            resumed.load_state_dict(off.state_dict())
            c=CPUAdamW(resumed,lr=.005);c.load_state_dict(b.state_dict())
            off,b=resumed,c
    with tempfile.TemporaryDirectory() as tmp:
        src=Path(tmp)/"source";src.write_bytes(b"checkpoint")
        dst=Path(tmp)/"export"/"checkpoint"
        item=hash_file(src);copy_verified(src,dst,item);assert hash_file(dst)==item
    manifest=json.loads((ROOT/"configs/models/anvil_sequential_model_files.json").read_bytes())
    protocol=json.loads((ROOT/"configs/research/anvil_ctde_acceptance.json").read_bytes())
    corpus=[s.identity for s in generate() if s.split=="train"]
    print("CTDE_SEQUENTIAL_IMAGE="+json.dumps({"schema":"anvil.ctde-sequential-image-cpu.v1",
        "torch":torch.__version__,"cuda_build":torch.version.cuda,
        "three_exact_optimizer_steps":True,"next_update_restore":True,
        "worker_and_controller_imported":True,"artifact_readback":True,
        "model_manifest_ref":digest(manifest),"protocol_ref":digest(protocol),
        "train_scenarios_ref":digest(corpus),"train_scenarios":len(corpus),
        "real_cuda":False,"environment":report["schema"]},sort_keys=True),flush=True)
if __name__=="__main__":main()
