"""Cold serialized-tensor recovery and read-only memory budgeting."""
import pytest
torch=pytest.importorskip("torch")
pytest.importorskip("safetensors")
from safetensors.torch import save_file
from hephaestus.training.anvil_checkpoint_salvage import verify_saved_model
from hephaestus.training.anvil_sequential import tensor_fingerprint
from hephaestus.training import anvil_bounded_adamw as bounded

def test_serialized_model_cold_comparison_and_exact_tied_alias(tmp_path):
    class Tied(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed=torch.nn.Embedding(7,3)
            self.head=torch.nn.Linear(3,7,bias=False)
            self.head.weight=self.embed.weight
            self.other=torch.nn.Parameter(torch.ones(3))
    a=Tied();b=Tied();b.load_state_dict(a.state_dict(),strict=True)
    directory=tmp_path/"model";directory.mkdir()
    save_file({"embed.weight":a.embed.weight.detach(),"other":a.other.detach()},str(directory/"model.safetensors"))
    assert verify_saved_model(b,tmp_path)==tensor_fingerprint(a.state_dict())
    with torch.no_grad():b.other.add_(1)
    with pytest.raises(ValueError,match="cold-loaded tensor differs"):verify_saved_model(b,tmp_path)
    b.load_state_dict(a.state_dict(),strict=True)
    b.head.weight=torch.nn.Parameter(b.head.weight.detach().clone())
    with pytest.raises(PermissionError,match="roster differs"):verify_saved_model(b,tmp_path)

def test_read_only_verification_does_not_inherit_optimizer_reserve(tmp_path,monkeypatch):
    GIB=bounded.GIB
    (tmp_path/"model").mkdir();file=tmp_path/"model"/"fixture";file.write_bytes(b"fixture")
    evictions=[]
    monkeypatch.setattr(bounded,"drop_file_cache",lambda path:evictions.append(path))
    monkeypatch.setattr(bounded,"available_cores",lambda:16)
    monkeypatch.setattr(bounded,"host_memory",lambda:(94_000_000_000,3*GIB))
    with pytest.raises(RuntimeError):bounded.worker_count(3*GIB,16)
    assert bounded.verification_workers(tmp_path)==2
    assert file in evictions
    monkeypatch.setattr(bounded,"host_memory",lambda:(94_000_000_000,GIB))
    with pytest.raises(RuntimeError,match="bounded checkpoint reader"):
        bounded.verification_workers(tmp_path)
