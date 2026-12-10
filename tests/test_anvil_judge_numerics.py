"""Pinned CPU Phi-family numerical research fixtures, not real GPU qualification."""
import math
from copy import deepcopy
import pytest
import torch
from transformers import Phi3Config,Phi3ForCausalLM
from hephaestus.llm.anvil_ctde_actor import HFCooperativeActor,PolicySample,schema_for
from hephaestus.schemas.anvil_ctde import PolicyIdentity,digest
from hephaestus.llm.anvil_judge_numerics import execution_profile,compare_shapes,prefix_candidate_sample,prefix_replay_terms

class Grammar:
    def matcher(self,obs):return []
    def mask(self,matcher,device):
        out=torch.ones(32,dtype=torch.bool,device=device)
        out[(len(matcher)+17)%32]=False
        return out
    def consume(self,matcher,token):matcher.append(token)

def fixture():
    torch.manual_seed(173)
    config=Phi3Config(vocab_size=32,hidden_size=64,intermediate_size=128,num_hidden_layers=2,
        num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=128,original_max_position_embeddings=128,
        bos_token_id=1,eos_token_id=2,pad_token_id=0,attention_dropout=0.,residual_dropout=0.,embd_pdrop=0.)
    config._attn_implementation="eager"
    a=object.__new__(HFCooperativeActor);a.model=Phi3ForCausalLM(config).float().eval()
    a.identity=PolicyIdentity("judge","sha256:"+"e"*64);a.device=torch.device("cpu")
    a.dirty=False;a.grammar=Grammar();a.eos=2
    prompt=(1,4,7,11,6,8);a.prompt_ids=lambda _:prompt
    obs={"role":"judge","allowed_options":["pass"],"visible_evidence":[]}
    sample=PolicySample({},prompt,(5,9,12,3,2),-10.,a.identity.checkpoint_ref,digest(schema_for(obs)),"eos")
    return a,obs,sample

@pytest.mark.parametrize("attention",["eager","sdpa"])
@pytest.mark.parametrize("precision",["fp32","bf16"])
def test_precision_matrix_and_layer_hooks(precision,attention):
    a,obs,sample=fixture()
    old=a.model.config._attn_implementation
    r=compare_shapes(a,obs,sample,precision=precision,attention=attention,trace_positions=(0,2,4))
    assert a.model.config._attn_implementation==old
    assert len(r["layer_differences"])==6 and len(r["cached_terms"])==sample.tokens
    assert all(math.isfinite(x["relative_l2"]) for x in r["layer_differences"])
    assert all(not layer._forward_hooks for layer in a.model.model.layers)
    if precision=="fp32":assert r["absolute_delta"]<=1e-5
    print("PHI_NUMERICS",precision,attention,r["absolute_delta"],r["max_token_delta"],r["layer_differences"])

@pytest.mark.parametrize("precision",["fp32","bf16"])
def test_matched_prefix_checkpoint_gradient(precision):
    a,obs,old=fixture()
    with execution_profile(a.model,a.device,precision,"eager"):
        generated,terms=prefix_candidate_sample(a,obs,271828,precision=precision,max_tokens=5)
        sample=PolicySample({},old.prompt_ids,generated,math.fsum(terms),old.policy_ref,old.grammar_ref,"length")
        reference=prefix_replay_terms(a,obs,sample,precision=precision,checkpointed=False)
        torch.testing.assert_close(reference.detach(),torch.tensor(terms),rtol=0,atol=1e-6)
        reference.sum().backward()
        grads=[p.grad.clone() for p in a.model.parameters()]
        a.model.zero_grad(set_to_none=True)
        candidate=prefix_replay_terms(a,obs,sample,precision=precision,checkpointed=True)
        torch.testing.assert_close(candidate.detach(),reference.detach(),rtol=0,atol=1e-6)
        candidate.sum().backward()
        for p,g in zip(a.model.parameters(),grads,strict=True):
            torch.testing.assert_close(p.grad,g,rtol=1e-5,atol=1e-6)
    assert a.model.config._attn_implementation=="eager"

def test_profile_restores_after_failure():
    a,_,_=fixture()
    with pytest.raises(RuntimeError,match="fixture"):
        with execution_profile(a.model,a.device,"fp32","sdpa"):
            raise RuntimeError("fixture")
    assert a.model.config._attn_implementation=="eager"

def test_trace_bounds_and_wrong_policy_rejected():
    a,obs,sample=fixture()
    with pytest.raises(ValueError):compare_shapes(a,obs,sample,precision="fp32",attention="eager",trace_positions=(5,))
    a.dirty=True
    with pytest.raises(PermissionError):prefix_replay_terms(a,obs,sample,precision="fp32",checkpointed=False)
