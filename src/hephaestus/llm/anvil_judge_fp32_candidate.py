"""Explicit, non-promoted Judge FP32/SDPA execution profile.

This qualification adapter binds fresh rollout samples to the profile and
keeps FP32/TF32 flags scoped through forward AND checkpoint recomputation.
No optimizer, checkpoint writer or provider action is available here.
"""
from contextlib import contextmanager
from dataclasses import dataclass
import math
from hephaestus.schemas.anvil_ctde import digest,MAX_NEW_TOKENS
from hephaestus.llm.anvil_judge_numerics import execution_profile

PROFILE={"schema":"anvil.judge-execution-profile.v1","role":"judge","precision":"fp32",
         "attention":"sdpa","tf32":False,"rollout":"cached","replay":"full_sequence",
         "activation_checkpointing":True,"teacher":"original_frozen_bf16",
         "promotion_authorized":False}
PROFILE_REF=digest(PROFILE)

@dataclass(frozen=True)
class ProfileSample:
    profile_ref:str
    sample:object

@contextmanager
def judge_fp32(actor):
    if actor.identity.role!="judge" or actor.dirty or actor.model.training:
        raise PermissionError("fresh eval-mode Judge required")
    before=(actor.autocast_bf16,actor.likelihood_execution,actor.native_selected_logits)
    try:
        with execution_profile(actor.model,actor.device,"fp32","sdpa"):
            actor.autocast_bf16=False
            actor.likelihood_execution="full_sequence"
            actor.native_selected_logits=False
            yield actor
    finally:
        actor.autocast_bf16,actor.likelihood_execution,actor.native_selected_logits=before

def sample_judge(actor,observation,seed,cap):
    if not 1<=cap<=MAX_NEW_TOKENS:raise ValueError("invalid token cap")
    with judge_fp32(actor):
        return ProfileSample(PROFILE_REF,actor.sample(observation,seed,max_tokens=cap))

def _gradient_summary(model):
    import torch
    params=[p for p in model.parameters() if p.requires_grad]
    grads=[p.grad for p in params if p.grad is not None]
    finite=bool(grads) and all(bool(torch.isfinite(g).all()) for g in grads)
    nonzero=finite and any(bool(torch.count_nonzero(g)) for g in grads)
    # Norms computed per tensor, no concatenated extra full-model allocation.
    norms=[float(torch.linalg.vector_norm(g.detach(),dtype=torch.float64)) for g in grads] if finite else []
    return dict(trainable_tensors=len(params),gradient_tensors=len(grads),finite=bool(finite),
                nonzero=bool(nonzero),norm=math.hypot(*norms) if finite else None)

def qualify_joint_backward(actor,records,replay,rows,*,progress=lambda *_:None):
    """Exact production PPO and preservation objective, zero optimizer steps.

    Teacher rows must be independently admitted. Caller caches the frozen
    original teacher via the existing BF16 teacher path before this function.
    Report both individual phases and accumulated gradients, without updating.
    """
    import torch
    if not records or not rows or not replay.admits(rows) or actor.reference is not None or not actor.reference_logits:
        raise PermissionError("admitted cached original teacher and fresh on-policy samples required")
    if any(not isinstance(s,ProfileSample) or s.profile_ref!=PROFILE_REF or not math.isfinite(a)
           for _,s,a in records):
        raise PermissionError("unbound numerical profile or invalid advantage")
    actor.model.zero_grad(set_to_none=True)
    # Import only at execution: sequential runtime itself imports this profile.
    from hephaestus.training.anvil_sequential import checkpoint_layers
    layers=checkpoint_layers(actor.model)
    evidence=[];cooperative=None;preservation=None;hooks=[]
    try:
        with judge_fp32(actor):
            for i,(obs,bound,advantage) in enumerate(records):
                progress("cooperative",i)
                sample=bound.sample
                lp=actor.logprob(obs,sample)
                old=lp.new_tensor(sample.old_logprob)
                error=abs(float((lp-old).detach()));tol=max(.1,.002*sample.tokens)
                row=dict(tokens=sample.tokens,absolute_delta=error if math.isfinite(error) else None,tolerance=tol,
                         within_tolerance=math.isfinite(error) and error<=tol,backward_executed=False)
                evidence.append(row)
                if not row["within_tolerance"]:return dict(profile_ref=PROFILE_REF,checkpoint_layers=layers,
                    likelihoods=evidence,cooperative_gradient=None,preservation_gradient=None,qualified=False,optimizer_steps=0)
                ratio=torch.exp(torch.clamp(lp-old,-20,20));a=lp.new_tensor(advantage)
                loss=-torch.minimum(ratio*a,torch.clamp(ratio,.8,1.2)*a)
                if not torch.isfinite(loss):raise FloatingPointError("cooperative loss")
                (loss/len(records)).backward()
                row["backward_executed"]=True
                del lp,old,ratio,a,loss
            cooperative=_gradient_summary(actor.model)
            # Preserve the actual accumulated gradients while measuring the
            # incremental role preservation objective by scalar loss and
            # final gradient evidence. Do not retain a second gradient copy.
            values=[];incoming={"tensors":0,"finite":True,"nonzero":False}
            def inspect_gradient(g):
                incoming["tensors"]+=1
                incoming["finite"]=incoming["finite"] and bool(torch.isfinite(g).all())
                incoming["nonzero"]=incoming["nonzero"] or bool(torch.count_nonzero(g))
                return g
            for p in actor.model.parameters():
                if p.requires_grad:hooks.append(p.register_hook(inspect_gradient))
            for i,r in enumerate(rows):
                progress("preservation",i)
                nll,kl=actor.preservation_loss([r])
                loss=.5*nll+.1*kl
                if not torch.isfinite(loss):raise FloatingPointError("preservation loss")
                (loss/len(rows)).backward()
                values.append(dict(nll=float(nll.detach()),kl=float(kl.detach())))
                del nll,kl,loss
            preservation=dict(rows=values,incoming_gradient=incoming,accumulated_gradient=_gradient_summary(actor.model))
            qualified=cooperative["finite"] and cooperative["nonzero"] and incoming["tensors"]>0 and incoming["finite"] and incoming["nonzero"] and preservation["accumulated_gradient"]["finite"] and preservation["accumulated_gradient"]["nonzero"]
            return dict(profile_ref=PROFILE_REF,checkpoint_layers=layers,likelihoods=evidence,
                cooperative_gradient=cooperative,preservation_gradient=preservation,qualified=bool(qualified),optimizer_steps=0)
    finally:
        for h in hooks:h.remove()
        actor.model.zero_grad(set_to_none=True)
