"""CPU memory/numerical contracts for the full-sequence replay candidate."""
import pytest
torch=pytest.importorskip("torch")
from copy import deepcopy
from types import SimpleNamespace
from hephaestus.llm.anvil_ctde_actor import HFCooperativeActor,PolicySample,schema_for
from hephaestus.schemas.anvil_ctde import PolicyIdentity,digest

class TinyCausal(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding=torch.nn.Embedding(13,8)
        self.head=torch.nn.Linear(8,13,bias=False)
        self.last_shape=None
    def get_input_embeddings(self):return self.embedding
    def forward(self,input_ids,attention_mask,use_cache=False,logits_to_keep=0):
        hidden=self.embedding(input_ids).cumsum(dim=1)
        if isinstance(logits_to_keep,torch.Tensor):hidden=hidden[:,logits_to_keep]
        logits=self.head(hidden)
        self.last_shape=tuple(logits.shape)
        return SimpleNamespace(logits=logits)

def bare(model,native=False):
    a=object.__new__(HFCooperativeActor)
    a.model=model;a.reference=None;a.reference_device=None;a.device=torch.device("cpu")
    a.autocast_bf16=False;a.native_selected_logits=native
    return a

def test_full_sequence_selected_logits_matches_fp32_reference_and_gradient():
    torch.manual_seed(29)
    reference=TinyCausal()
    ids=(1,2,3,4,5,6);start,stop=2,5
    x=torch.tensor([ids])
    baseline=reference(input_ids=x,attention_mask=torch.ones_like(x)).logits[0].float()[start:stop]
    baseline.square().mean().backward()
    for native in (False,True):
        candidate=deepcopy(reference);candidate.zero_grad(set_to_none=True)
        a=bare(candidate,native)
        out=a._logits(ids,positions=(start,stop))
        torch.testing.assert_close(out,baseline.detach(),rtol=1e-6,atol=1e-6)
        assert candidate.last_shape[1]==(stop-start if native else len(ids))
        out.square().mean().backward()
        for p,q in zip(reference.parameters(),candidate.parameters(),strict=True):
            torch.testing.assert_close(p.grad,q.grad,rtol=1e-5,atol=1e-7)

def test_native_selection_refuses_unsupported_model():
    class Unsupported(TinyCausal):
        def forward(self,input_ids,attention_mask,use_cache=False):
            return super().forward(input_ids,attention_mask,use_cache)
    with pytest.raises(RuntimeError,match="not admitted"):
        bare(Unsupported(),True)._logits((1,2,3),positions=(0,2))

def test_mixed_precision_cached_grad_path_fails_closed():
    a=bare(TinyCausal())
    a.device=torch.device("cuda");a.autocast_bf16=True
    a.likelihood_execution="matched_cached"
    with pytest.raises(RuntimeError,match="unqualified differentiable cached"):
        a.likelihood_terms(None,None)

def test_compare_per_token_restores_mode_even_on_failure():
    a=bare(TinyCausal());a.likelihood_execution="full_sequence"
    def terms(obs,sample):
        assert not torch.is_grad_enabled()
        return torch.tensor([-1.,-2.] if a.likelihood_execution=="matched_cached" else [-1.,-2.125])
    a.likelihood_terms=terms
    sample=SimpleNamespace(old_logprob=-3.,tokens=2)
    result=a.compare_likelihood_paths({},sample)
    assert result["absolute_deltas"]==[0.,.125]
    assert result["max_absolute_delta"]==.125
    assert a.likelihood_execution=="full_sequence"
    def fail(obs,sample):raise ValueError("fixture")
    a.likelihood_terms=fail
    with pytest.raises(ValueError):a.compare_likelihood_paths({},sample)
    assert a.likelihood_execution=="full_sequence"

def test_repeated_autocast_weight_storage_growth():
    torch.manual_seed(7)
    base=torch.nn.Linear(64,64,bias=False)
    def retained(n,shared):
        model=deepcopy(base)
        x=torch.randn(1,64,requires_grad=True)
        seen={}
        def pack(t):
            if t.dtype==torch.bfloat16 and t.numel()==64**2:
                storage=t.untyped_storage()
                seen[storage.data_ptr()]=storage.nbytes()
            return t
        with torch.autograd.graph.saved_tensors_hooks(pack,lambda t:t):
            if shared:
                with torch.autocast("cpu",dtype=torch.bfloat16,cache_enabled=True):
                    outputs=[model(x).float() for _ in range(n)]
            else:
                outputs=[]
                for _ in range(n):
                    with torch.autocast("cpu",dtype=torch.bfloat16,cache_enabled=False):
                        outputs.append(model(x).float())
            count=len(seen)
            torch.stack(outputs).square().mean().backward()
        return count
    assert retained(1,False)==1
    assert retained(4,False)==4
    assert retained(16,False)==16
    assert retained(16,True)==1
