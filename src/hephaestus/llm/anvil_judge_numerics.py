"""Experimental precision/shape diagnosis. No production dispatch or optimizer.

The same admitted sequence is scored under a controlled precision/backend
matrix. Hook summaries keep only selected hidden rows on CPU, never export
token identities or activations. The prefix candidate uses identical forward
shapes in rollout and replay and checkpoints scalar likelihoods independently.
"""
from contextlib import contextmanager
import math

@contextmanager
def execution_profile(model, device, precision, attention):
    import torch
    if precision not in ("fp32","bf16") or attention not in ("eager","sdpa"):
        raise ValueError("unadmitted numerical profile")
    if any(p.dtype!=torch.float32 for p in model.parameters() if p.is_floating_point()):
        raise PermissionError("FP32 master weights required for controlled comparison")
    if model.training:raise PermissionError("evaluation semantics required")
    old=model.config._attn_implementation
    if old not in ("eager","sdpa"):raise PermissionError("unadmitted original attention backend")
    old_matmul=torch.backends.cuda.matmul.allow_tf32
    old_cudnn=torch.backends.cudnn.allow_tf32
    old_precision=torch.get_float32_matmul_precision()
    try:
        # Keep the FP32 control strict, not a TF32 approximation.
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        if attention!=old:
            if not callable(getattr(model,"set_attn_implementation",None)):
                raise RuntimeError("model has no explicit attention switch")
            model.set_attn_implementation(attention)
        if model.config._attn_implementation!=attention:
            raise RuntimeError("attention implementation differs")
        yield
    finally:
        try:
            if model.config._attn_implementation!=old:model.set_attn_implementation(old)
            if model.config._attn_implementation!=old:raise RuntimeError("attention restoration failed")
        finally:
            torch.set_float32_matmul_precision(old_precision)
            torch.backends.cuda.matmul.allow_tf32=old_matmul
            torch.backends.cudnn.allow_tf32=old_cudnn

def _forward(model,x,mask,precision,**kwargs):
    import torch
    with torch.autocast(device_type=x.device.type,dtype=torch.bfloat16,
                        enabled=precision=="bf16",cache_enabled=False):
        return model(input_ids=x,attention_mask=mask,**kwargs)

def _masked(row,allowed,token):
    import torch
    if not bool(allowed[token]):raise ValueError("token violates fixed grammar")
    lp=torch.log_softmax(row.float().masked_fill(~allowed,float("-inf")),dim=-1)
    if not torch.isfinite(lp[allowed]).all():raise FloatingPointError("invalid masked likelihood")
    return lp[token]

def _admit(actor,observation,sample):
    from hephaestus.llm.anvil_ctde_actor import schema_for,MAX_CONTEXT_TOKENS
    from hephaestus.schemas.anvil_ctde import digest,MAX_NEW_TOKENS
    if actor.dirty or sample.policy_ref!=actor.identity.checkpoint_ref or sample.grammar_ref!=digest(schema_for(observation)):
        raise PermissionError("policy or grammar identity differs")
    if tuple(sample.prompt_ids)!=actor.prompt_ids(observation):
        raise PermissionError("prompt differs")
    if not 1<=sample.tokens<=MAX_NEW_TOKENS or len(sample.prompt_ids)+sample.tokens>MAX_CONTEXT_TOKENS:
        raise ValueError("sample exceeds bound")

def _masks(actor,observation,sample):
    matcher=actor.grammar.matcher(observation)
    masks=[]
    for token in sample.generated_ids:
        allowed=actor.grammar.mask(matcher,actor.device)
        if not bool(allowed[token]):raise ValueError("invalid retained token")
        masks.append(allowed)
        actor.grammar.consume(matcher,token)
    return masks

def _hidden(output):
    import torch
    x=output[0] if isinstance(output,(tuple,list)) else output
    if not isinstance(x,torch.Tensor) or x.ndim!=3 or x.shape[0]!=1:
        raise ValueError("unexpected layer output")
    return x

def compare_shapes(actor,observation,sample,*,precision,attention,trace_positions=()):
    """No-grad paired scores. Trace positions are generated-token indices, not IDs."""
    import torch
    from hephaestus.training.anvil_distributed import transformer_layers
    _admit(actor,observation,sample)
    if len(trace_positions)>8 or len(set(trace_positions))!=len(trace_positions) or any(type(i) is not int or not 0<=i<sample.tokens for i in trace_positions):
        raise ValueError("invalid trace position")
    model=actor.model;device=actor.device
    prompt=sample.prompt_ids;generated=sample.generated_ids
    cached=[];full=[];captures={};handles=[];mode="full";step=-1
    layers=transformer_layers(model) if trace_positions else []
    def hook(index):
        def capture(_,args,output):
            x=_hidden(output)
            if mode=="full":
                for i in trace_positions:
                    captures[(index,i,"full")]=x[0,len(prompt)+i-1].detach().float().cpu().clone()
            elif step in trace_positions:
                captures[(index,step,"cached")]=x[0,-1].detach().float().cpu().clone()
        return capture
    try:
        with execution_profile(model,device,precision,attention),torch.no_grad():
            for i,layer in enumerate(layers):handles.append(layer.register_forward_hook(hook(i)))
            masks=_masks(actor,observation,sample)
            ids=torch.tensor([prompt+generated],device=device,dtype=torch.long)
            out=_forward(model,ids,torch.ones_like(ids),precision,use_cache=False)
            for i,tok in enumerate(generated):
                full.append(float(_masked(out.logits[0,len(prompt)+i-1],masks[i],tok)))
            del out,ids
            mode="cached";past=None
            for i,tok in enumerate(generated):
                step=i
                ids=torch.tensor([prompt if i==0 else (generated[i-1],)],device=device,dtype=torch.long)
                out=_forward(model,ids,torch.ones((1,len(prompt)+i),device=device,dtype=torch.long),
                             precision,use_cache=True,past_key_values=past)
                cached.append(float(_masked(out.logits[0,-1],masks[i],tok)))
                past=out.past_key_values
                del out
            del past
    finally:
        for h in handles:h.remove()
    layer_rows=[]
    for index in range(len(layers)):
        for i in trace_positions:
            a=captures[(index,i,"cached")];b=captures[(index,i,"full")]
            diff=a-b
            norm=float(torch.linalg.vector_norm(diff))
            denom=max(float(torch.linalg.vector_norm(a)),1e-12)
            layer_rows.append(dict(layer=index,position=i+1,max_abs=float(diff.abs().max()),relative_l2=norm/denom))
    del captures
    delta=[b-a for a,b in zip(cached,full,strict=True)]
    return dict(precision=precision,attention=attention,cached_terms=cached,full_terms=full,
                cached_total=math.fsum(cached),full_total=math.fsum(full),absolute_delta=abs(math.fsum(delta)),
                max_token_delta=max(map(abs,delta)),layer_differences=layer_rows)

def prefix_row(model,ids,precision):
    """Stateless prefix forward; both rollout and replay must use this exact function."""
    import torch
    if not callable(model):raise TypeError("model required")
    return _forward(model,ids,torch.ones_like(ids),precision,use_cache=False).logits[0,-1].float()

def prefix_candidate_sample(actor,observation,seed,*,precision,max_tokens):
    """Experimental sampling; returns token trace only, never a production PolicySample."""
    import torch
    from hephaestus.llm.anvil_ctde_actor import MAX_CONTEXT_TOKENS
    from hephaestus.schemas.anvil_ctde import MAX_NEW_TOKENS
    if actor.dirty or actor.model.training or not 1<=max_tokens<=MAX_NEW_TOKENS:
        raise PermissionError("unadmitted experimental sampling")
    prompt=actor.prompt_ids(observation)
    cap=min(max_tokens,MAX_CONTEXT_TOKENS-len(prompt))
    if cap<1:raise ValueError("prefix cap")
    generated=[];terms=[];matcher=actor.grammar.matcher(observation)
    generator=torch.Generator(device=actor.device);generator.manual_seed(seed)
    with torch.no_grad():
        for _ in range(cap):
            ids=torch.tensor([prompt+tuple(generated)],device=actor.device,dtype=torch.long)
            row=prefix_row(actor.model,ids,precision)
            allowed=actor.grammar.mask(matcher,row.device)
            lp=torch.log_softmax(row.masked_fill(~allowed,float("-inf")),dim=-1)
            if not torch.isfinite(lp[allowed]).all():raise FloatingPointError("invalid prefix likelihood")
            token=int(torch.multinomial(lp.exp(),1,generator=generator).item())
            terms.append(float(lp[token]));generated.append(token);actor.grammar.consume(matcher,token)
            if token==actor.eos:break
    return tuple(generated),terms

def prefix_replay_terms(actor,observation,sample,*,precision,checkpointed):
    """Exact prefix objective; no detached KV state, no production mode switch.

    One checkpoint per scalar term saves the prefix/mask, not each token's
    complete transformer graph. Backward recomputes the original forward.
    """
    import torch
    from torch.utils.checkpoint import checkpoint
    _admit(actor,observation,sample)
    if checkpointed and not torch.is_grad_enabled():raise ValueError("checkpointed replay requires gradients")
    masks=_masks(actor,observation,sample)
    terms=[]
    for i,token in enumerate(sample.generated_ids):
        ids=torch.tensor([sample.prompt_ids+sample.generated_ids[:i]],device=actor.device,dtype=torch.long)
        def term(x,allowed,token=token):
            return _masked(prefix_row(actor.model,x,precision),allowed,token)
        terms.append(checkpoint(term,ids,masks[i],use_reentrant=False) if checkpointed else term(ids,masks[i]))
    return torch.stack(terms)

def original_profile(actor,observation,sample):
    """Actual existing actor methods without changing the original CUDA flags."""
    import torch
    cfg=actor.model.config
    old=actor.likelihood_execution
    before=actor.autocast_bf16
    if not before or old not in ("matched_cached","full_sequence"):
        raise PermissionError("original BF16 actor required")
    with torch.no_grad():
        result=actor.compare_likelihood_paths(observation,sample)
    if actor.likelihood_execution!=old or actor.autocast_bf16!=before:
        raise RuntimeError("original profile changed")
    return dict(attention=cfg._attn_implementation,
                tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
                tf32_cudnn=torch.backends.cudnn.allow_tf32,
                matmul_precision=torch.get_float32_matmul_precision(),
                cached_terms=result["cached_terms"],full_terms=result["full_terms"],
                cached_total=math.fsum(result["cached_terms"]),full_total=math.fsum(result["full_terms"]),
                absolute_delta=abs(math.fsum(result["full_terms"])-math.fsum(result["cached_terms"])))

def matched_candidate(actor,observation,seed,*,precision,attention,mode,cap,deadline_check=lambda:None):
    """Fresh matched-policy sample and zero-step backward. No mutation of model weights.

    Run within an explicitly selected numerical profile. Prefix mode is
    experimental, never exported as a production policy sample. Gradient
    evidence is finite/nonzero only, not full-model reference equivalence.
    """
    import torch
    from hephaestus.llm.anvil_ctde_actor import PolicySample,schema_for
    from hephaestus.schemas.anvil_ctde import digest
    from hephaestus.training.anvil_sequential import checkpoint_layers
    if mode not in ("full","prefix") or not 1<=cap<=384:raise ValueError("invalid candidate")
    if not any(p.requires_grad for p in actor.model.parameters()):
        raise PermissionError("trainable master weights required")
    before=actor.autocast_bf16;old=actor.likelihood_execution;native=actor.native_selected_logits
    actor.model.zero_grad(set_to_none=True)
    try:
        with execution_profile(actor.model,actor.device,precision,attention):
            actor.autocast_bf16=precision=="bf16" and actor.device.type=="cuda"
            actor.native_selected_logits=False
            deadline_check()
            if mode=="full":
                # CPU BF16 actor autocast semantics differ; this path is hardware-only for BF16.
                if precision=="bf16" and actor.device.type!="cuda":raise PermissionError("full BF16 candidate requires CUDA")
                sample=actor.sample(observation,seed,max_tokens=cap)
                actor.likelihood_execution="full_sequence"
                layers=checkpoint_layers(actor.model)
                terms=actor.likelihood_terms(observation,sample)
            else:
                generated,old_terms=prefix_candidate_sample(actor,observation,seed,precision=precision,max_tokens=cap)
                sample=PolicySample({},actor.prompt_ids(observation),generated,math.fsum(old_terms),
                                    actor.identity.checkpoint_ref,digest(schema_for(observation)),
                                    "eos" if generated[-1]==actor.eos else "length")
                layers=0
                terms=prefix_replay_terms(actor,observation,sample,precision=precision,checkpointed=True)
            deadline_check()
            total=float(terms.detach().sum());tol=max(.1,.002*sample.tokens)
            error=abs(total-sample.old_logprob)
            backward=False;finite=False;grad_count=0
            if math.isfinite(error) and error<=tol and terms.requires_grad:
                terms.sum().backward()
                backward=True
                grads=[p.grad for p in actor.model.parameters() if p.grad is not None]
                grad_count=len(grads)
                finite=bool(grads) and all(bool(torch.isfinite(g).all()) for g in grads) and any(bool(torch.count_nonzero(g)) for g in grads)
                del grads
            return dict(mode=mode,precision=precision,attention=attention,tokens=sample.tokens,
                        sample_ref=digest(dict(prompt=sample.prompt_ids,generated=sample.generated_ids,
                                               precision=precision,attention=attention,mode=mode)),
                        sampled_total=sample.old_logprob,replay_total=total,absolute_delta=error,tolerance=tol,
                        within_tolerance=math.isfinite(error) and error<=tol,backward_executed=backward,
                        finite_nonzero_grad=finite,gradient_tensor_count=grad_count,checkpoint_layers=layers)
    finally:
        actor.model.zero_grad(set_to_none=True)
        actor.autocast_bf16=before;actor.likelihood_execution=old;actor.native_selected_logits=native
