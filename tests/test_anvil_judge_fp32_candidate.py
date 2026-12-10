"""Candidate-only actual Phi-family CPU checks, no pretrained model download."""
from types import SimpleNamespace
import torch
import pytest
from transformers import Phi3Config,Phi3ForCausalLM
from hephaestus.llm.anvil_ctde_actor import HFCooperativeActor,PolicySample,schema_for
from hephaestus.llm.anvil_judge_fp32_candidate import PROFILE_REF,ProfileSample,judge_fp32,qualify_joint_backward
from hephaestus.schemas.anvil_ctde import PolicyIdentity,digest

class Grammar:
    def matcher(self,obs):return []
    def mask(self,m,device):return torch.ones(32,dtype=torch.bool,device=device)
    def consume(self,m,t):m.append(t)

def fixture():
    torch.manual_seed(173)
    c=Phi3Config(vocab_size=32,hidden_size=64,intermediate_size=128,num_hidden_layers=2,
        num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=128,original_max_position_embeddings=128,
        bos_token_id=1,eos_token_id=2,pad_token_id=0,attention_dropout=0.,residual_dropout=0.,embd_pdrop=0.)
    c._attn_implementation="eager"
    a=object.__new__(HFCooperativeActor);a.model=Phi3ForCausalLM(c).float().eval()
    a.identity=PolicyIdentity("judge","sha256:"+"e"*64);a.device=torch.device("cpu")
    a.dirty=False;a.grammar=Grammar();a.eos=2;a.reference=None;a.reference_device=None
    a.autocast_bf16=True;a.likelihood_execution="matched_cached";a.native_selected_logits=False;a.progress=None
    prompt=(1,4,7,11,6,8);a.prompt_ids=lambda _:prompt
    obs={"role":"judge","allowed_options":["pass"],"visible_evidence":[]}
    s=PolicySample({},prompt,(5,9,12,3,2),-10.,a.identity.checkpoint_ref,digest(schema_for(obs)),"eos")
    with judge_fp32(a),torch.no_grad():old=float(a.logprob(obs,s))
    s=PolicySample({},prompt,s.generated_ids,old,s.policy_ref,s.grammar_ref,"eos")
    row={"input_ids":prompt+s.generated_ids,"assistant_start":len(prompt)}
    with judge_fp32(a),torch.no_grad():teacher=a._logits(row["input_ids"],positions=(len(prompt)-1,len(row["input_ids"])-1)).detach().cpu()+.01*torch.arange(32)
    a.reference_logits={digest(row):teacher}
    return a,obs,s,row

def test_profile_restores_and_no_weight_mutation():
    a,obs,s,row=fixture()
    before={n:p.detach().clone() for n,p in a.model.named_parameters()}
    r=qualify_joint_backward(a,[(obs,ProfileSample(PROFILE_REF,s),1.)],SimpleNamespace(admits=lambda rows:rows==[row]),[row])
    assert r["qualified"] and r["optimizer_steps"]==0 and r["checkpoint_layers"]==2
    assert r["likelihoods"][0]["backward_executed"] and r["preservation_gradient"]["accumulated_gradient"]["finite"]
    assert a.model.config._attn_implementation=="eager" and a.autocast_bf16 and a.likelihood_execution=="matched_cached"
    for n,p in a.model.named_parameters():assert torch.equal(p,before[n]) and p.grad is None

def test_old_profile_and_unadmitted_rows_rejected():
    a,obs,s,row=fixture()
    with pytest.raises(PermissionError):qualify_joint_backward(a,[(obs,s,1.)],SimpleNamespace(admits=lambda _:True),[row])
    with pytest.raises(PermissionError):qualify_joint_backward(a,[(obs,ProfileSample(PROFILE_REF,s),1.)],SimpleNamespace(admits=lambda _:False),[row])
