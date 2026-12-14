"""Original cached gradient equivalence, including dynamic sliding-window cache.

Random tiny local architectures; no model download and no claim of CUDA
qualification. The same code runs inside the pinned runtime image.
"""
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
import pytest
torch=pytest.importorskip("torch")
pytest.importorskip("transformers")
from hephaestus.llm.anvil_ctde_actor import HFCooperativeActor,PolicySample,schema_for
from hephaestus.llm.anvil_cached_replay import backward_cached,PROFILE_REF
from hephaestus.schemas.anvil_ctde import PolicyIdentity,digest
from hephaestus.training.anvil_sequential import checkpoint_layers
from hephaestus.training.anvil_ctde import optimize_role

class Grammar:
    def matcher(self,obs):return []
    def mask(self,matcher,device):
        mask=torch.ones(32,dtype=torch.bool,device=device)
        mask[(len(matcher)+17)%32]=False
        return mask
    def consume(self,matcher,token):matcher.append(token)

def model_for(kind):
    from transformers import Ministral3Config,Ministral3ForCausalLM,Qwen3Config,Qwen3ForCausalLM,GraniteConfig,GraniteForCausalLM
    common=dict(vocab_size=32,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
                num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=128,
                bos_token_id=1,eos_token_id=2,pad_token_id=0,attention_dropout=0.)
    if kind.startswith("ministral"):
        config=Ministral3Config(**common,head_dim=8,sliding_window=4 if kind.endswith("sliding") else None,
                              rope_parameters={"rope_type":"yarn","rope_theta":10000.0,"factor":2.0,
                                               "original_max_position_embeddings":64,
                                               "max_position_embeddings":128,
                                               "beta_fast":32.0,"beta_slow":1.0,
                                               "mscale":1.0,"mscale_all_dim":1.0,
                                               "llama_4_scaling_beta":0.1})
        cls=Ministral3ForCausalLM
    elif kind=="qwen":
        config=Qwen3Config(**common,head_dim=8)
        cls=Qwen3ForCausalLM
    else:
        config=GraniteConfig(**common)
        cls=GraniteForCausalLM
    config._attn_implementation="eager"
    return cls(config).float().eval()

def actor_for(model,*,bf16=False):
    a=object.__new__(HFCooperativeActor)
    a.model=model;a.device=torch.device("cpu")
    a.reference=None;a.reference_device=None;a.autocast_bf16=False
    a.native_selected_logits=False;a.identity=PolicyIdentity("diagnosis","sha256:"+"a"*64)
    a.grammar=Grammar();a.dirty=False;a.progress=None
    a.likelihood_execution="matched_cached"
    a.prompt_ids=lambda obs:(1,4,7,11,6,8,5)
    if bf16:
        def step(prompt,generated,past):
            ids=prompt if past is None and not generated else ((generated[-1],) if past is not None else prompt+tuple(generated))
            x=torch.tensor([ids])
            with torch.autocast("cpu",dtype=torch.bfloat16,cache_enabled=False):
                out=model(input_ids=x,attention_mask=torch.ones((1,len(prompt)+len(generated)),dtype=torch.long),
                          past_key_values=past,use_cache=True)
            return out.logits[0,-1].float(),out.past_key_values
        a._rollout_step=step
    return a

OBS={"role":"diagnosis","allowed_options":["pass"],"visible_evidence":[]}

def sample_for(actor):
    sample=PolicySample({},actor.prompt_ids(OBS),(5,9,12,3,2),0.,actor.identity.checkpoint_ref,
                        digest(schema_for(OBS)),"eos")
    with torch.no_grad():old=sum(float(x) for x in actor.likelihood_terms(OBS,sample))
    return replace(sample,old_logprob=old)

@pytest.mark.parametrize("kind",["ministral","ministral_sliding","qwen","granite"])
def test_cached_reverse_propagates_all_attention_gradients(kind):
    torch.manual_seed(713)
    model=model_for(kind);candidate=deepcopy(model)
    ref=actor_for(model);a=actor_for(candidate)
    sample=sample_for(ref)
    def objective(lp):
        return -(torch.exp(lp-lp.new_tensor(sample.old_logprob))*.7)
    loss=objective(ref.logprob(OBS,sample));loss.backward()
    assert checkpoint_layers(candidate)==2
    value,evidence=backward_cached(a,OBS,sample,objective)
    assert value==pytest.approx(float(loss.detach()),abs=1e-5)
    assert evidence["profile_ref"]==PROFILE_REF and evidence["backward_executed"]
    assert evidence["absolute_delta"]<=evidence["tolerance"]
    assert evidence["cache_tape_bytes"]>0
    for (name,p),(other,q) in zip(model.named_parameters(),candidate.named_parameters(),strict=True):
        assert name==other
        assert p.grad is not None and q.grad is not None,name
        torch.testing.assert_close(p.grad,q.grad,rtol=5e-5,atol=2e-6,msg=name)

def test_bf16_cached_repair_completes_actual_optimizer_update():
    torch.manual_seed(135)
    model=model_for("ministral");a=actor_for(model,bf16=True)
    sample=sample_for(a)
    checkpoint_layers(model)
    # Force the exact incident's full-sequence discrepancy while leaving
    # the original sampled behavior likelihood unchanged.
    a.logprob=lambda obs,s:next(model.parameters()).sum()*0+s.old_logprob+.4
    a.preservation_loss=lambda rows:(next(model.parameters()).square().mean(),next(model.parameters()).square().mean())
    opt=torch.optim.AdamW(model.parameters(),lr=.001)
    before=[p.detach().clone() for p in model.parameters()]
    t=SimpleNamespace(role="diagnosis",observation=OBS,sample=sample)
    rows=[{"input_ids":[1,2],"assistant_start":1}]
    receipt=optimize_role(a,opt,[(t,.7)],rows,replay_admission=lambda _:True,repair_cached_likelihood=True)
    assert receipt["optimizer_updates"]==1 and len(receipt["cached_likelihood_repairs"])==1
    assert receipt["cached_likelihood_repairs"][0]["full_sequence_absolute_delta"]>.1
    assert receipt["cached_likelihood_repairs"][0]["backward_executed"]
    assert any(not torch.equal(p,q) for p,q in zip(model.parameters(),before,strict=True))

def test_cached_original_behavior_mismatch_is_not_rewritten():
    model=model_for("ministral");a=actor_for(model)
    sample=sample_for(a)
    checkpoint_layers(model)
    sample=replace(sample,old_logprob=sample.old_logprob-1)
    with pytest.raises(ValueError,match="original cached likelihood differs"):
        backward_cached(a,OBS,sample,lambda lp:-lp)
    assert all(p.grad is None for p in model.parameters())
