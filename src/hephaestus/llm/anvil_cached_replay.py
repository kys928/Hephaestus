"""Memory-bounded gradient replay of the original cached decoding policy.

The rollout's behavior log-probability, tokens, actions and reward are immutable.
A reverse-mode sweep propagates ALL K/V adjoints across token boundaries;
detached cache leaves are only a recomputation boundary, not truncated BPTT.
Only one token-forward graph is live at a time. The prefill is checkpointed
by layer, with functional cache updates to prevent double mutation on recompute.
"""
from copy import copy
from math import isfinite,fsum
from hephaestus.schemas.anvil_ctde import digest
from hephaestus.llm.anvil_ctde_actor import schema_for,MAX_CONTEXT_TOKENS
from hephaestus.schemas.anvil_ctde import MAX_NEW_TOKENS

PROFILE={"schema":"anvil.cached-likelihood-repair.v1",
    "behavior":"original cached categorical policy; original token IDs and logprob",
    "gradient":"reverse-mode across all cache states; one decode forward at a time",
    "cache":"DynamicLayer and DynamicSlidingWindowLayer; no quantization",
    "precision":"original actor autocast and attention backend",
    "tolerance":"max(0.1, 0.002 * tokens)",
    "full_sequence_first":True,"production_promotion":False}
PROFILE_REF=digest(PROFILE)

def admitted_cache(cache):
    from transformers.cache_utils import DynamicCache,DynamicLayer,DynamicSlidingWindowLayer
    if type(cache) is not DynamicCache or cache.offloading:
        raise PermissionError("cached replay requires ordinary DynamicCache")
    if not cache.layers or any(type(layer) not in (DynamicLayer,DynamicSlidingWindowLayer)
                               for layer in cache.layers):
        raise PermissionError("unsupported cached replay layer type")
    return cache

def clone_cache(cache):
    """Clone mutable containers only; tensors are immutable inputs to cat."""
    clone=copy(cache)
    clone.layers=[copy(layer) for layer in cache.layers]
    return clone

def cache_tensors(cache):
    admitted_cache(cache)
    tensors=[]
    for layer in cache.layers:
        if not layer.is_initialized or layer.keys is None or layer.values is None:
            raise PermissionError("incomplete decoded cache")
        tensors.extend((layer.keys,layer.values))
    return tensors

def checkpoint_cached_layer(layer,original,args,kwargs):
    """Checkpoint a layer with explicit K/V inputs and outputs.

    A cache object is ordinarily mutated by its forward. Reusing the same
    object in checkpoint recomputation would append a token twice. Every
    evaluation instead sees the original per-layer cache and updates a
    private shallow copy. Publish the new state only on the actual forward.
    """
    from torch.utils.checkpoint import checkpoint
    cache=admitted_cache(kwargs["past_key_values"])
    idx=getattr(getattr(layer,"self_attn",None),"layer_idx",None)
    if type(idx) is not int or not 0<=idx<len(cache.layers):
        raise PermissionError("cache checkpoint layer identity differs")
    snapshot=clone_cache(cache)
    prior=snapshot.layers[idx]
    kw={k:v for k,v in kwargs.items() if k!="past_key_values"}
    metadata={}
    def run(*inputs,**rest):
        local=clone_cache(snapshot)
        local.layers[idx].keys,local.layers[idx].values=inputs[-2:]
        hidden=original(*inputs[:-2],past_key_values=local,**rest)
        updated=local.layers[idx]
        if not metadata:
            metadata.update({k:v for k,v in vars(updated).items() if k not in ("keys","values")})
        return hidden,updated.keys,updated.values
    hidden,keys,values=checkpoint(run,*args,prior.keys,prior.values,
                                  use_reentrant=False,**kw)
    updated=copy(prior)
    vars(updated).update(metadata)
    updated.keys,updated.values=keys,values
    cache.layers[idx]=updated
    return hidden

class CacheTape:
    """Linear-size detached cache history (prompt state plus new token slices)."""
    def __init__(self):
        self.template=None
        self.parts=[]
        self.starts=[]
        self.windows=[]
        self.lengths=[]
        self.history=None
        self.prompt_length=None
        self.count=0

    def append(self,cache,seen):
        import torch
        tensors=cache_tensors(cache)
        if self.template is None:
            self.prompt_length=seen
            self.template=clone_cache(cache)
            for layer in self.template.layers:
                layer.keys=layer.values=None
            for layer in cache.layers:
                if layer.is_sliding and layer.sliding_window<2:
                    raise PermissionError("empty sliding cache not admitted")
                self.windows.extend([layer.sliding_window-1 if layer.is_sliding else None]*2)
            self.parts=[[] for _ in tensors]
            self.starts=[seen-t.shape[-2] for t in tensors]
            self.lengths=[[] for _ in tensors]
        elif seen!=self.prompt_length+self.count:
            raise PermissionError("cached replay token positions differ")
        if len(tensors)!=len(self.parts):
            raise PermissionError("cached replay layer roster changed")
        for i,t in enumerate(tensors):
            expected=min(seen,self.windows[i]) if self.windows[i] is not None else seen
            if t.ndim!=4 or t.shape[0]!=1 or t.shape[-2]!=expected or t.shape[-2]<1:
                raise PermissionError("cached replay tensor geometry differs")
            self.lengths[i].append(t.shape[-2])
            self.parts[i].append((t if self.count==0 else t[..., -1:, :]).detach().clone())
        if any(layer.get_seq_length()!=seen for layer in cache.layers):
            raise PermissionError("cached replay cumulative positions differ")
        self.count+=1

    def seal(self):
        import torch
        self.history=[]
        # Consume lists one layer at a time to avoid doubling the entire tape.
        for pieces in self.parts:
            self.history.append(torch.cat(pieces,dim=-2) if len(pieces)>1 else pieces[0])
            pieces.clear()

    def tensors_at(self,index):
        if self.history is None or not 0<=index<self.count:raise ValueError("invalid tape position")
        seen=self.prompt_length+index
        result=[]
        for history,start,lengths in zip(self.history,self.starts,self.lengths,strict=True):
            stop=seen-start;begin=stop-lengths[index]
            if not 0<=begin<stop<=history.shape[-2]:raise PermissionError("cached tape slice differs")
            result.append(history[...,begin:stop,:])
        return result

    def restore(self,index):
        cache=clone_cache(self.template)
        seen=self.prompt_length+index
        leaves=[t.contiguous().detach().requires_grad_(True) for t in self.tensors_at(index)]
        for i,layer in enumerate(cache.layers):
            layer.keys,layer.values=leaves[2*i:2*i+2]
            if layer.is_sliding:layer.cumulative_length=seen
        if any(layer.get_seq_length()!=seen for layer in cache.layers):
            raise PermissionError("restored cache positions differ")
        return cache,leaves

    @property
    def bytes(self):
        return sum(t.numel()*t.element_size() for t in self.history)

def masked_term(actor,row,mask,token):
    import torch
    if not bool(mask[token]):raise PermissionError("retained token violates original grammar")
    lp=torch.log_softmax(row.masked_fill(~mask,float("-inf")),dim=-1)
    if not torch.isfinite(lp[mask]).all():raise FloatingPointError("invalid cached replay logits")
    return lp[token]

def backward_cached(actor,observation,sample,loss_for_logprob,*,progress=None):
    """Replay the behavior tokens, compute the unchanged loss, then its VJP.

    loss_for_logprob accepts a differentiable scalar and returns the original
    PPO objective (including batch normalization). There is no optimizer step
    in this helper. The caller retains the normal global gradient clipping.
    """
    import torch
    if (actor.dirty or actor.model.training or sample.policy_ref!=actor.identity.checkpoint_ref
            or sample.grammar_ref!=digest(schema_for(observation))
            or tuple(sample.prompt_ids)!=actor.prompt_ids(observation)
            or not 1<=sample.tokens<=MAX_NEW_TOKENS
            or len(sample.prompt_ids)+sample.tokens>MAX_CONTEXT_TOKENS
            or not isfinite(sample.old_logprob)):
        raise PermissionError("cached replay sample identity differs")
    tape=CacheTape();masks=[];terms=[]
    matcher=actor.grammar.matcher(observation)
    prompt=sample.prompt_ids;generated=sample.generated_ids
    # The forward tape and reverse recomputation use the same gradient-enabled
    # execution mode, layout and original BF16 backend. Release each graph
    # immediately after capturing its immutable numerical state.
    past=None
    for i,token in enumerate(generated):
        row,out=actor._rollout_step(prompt,generated[:i],past)
        mask=actor.grammar.mask(matcher,row.device)
        terms.append(float(masked_term(actor,row,mask,token).detach()))
        masks.append(mask)
        actor.grammar.consume(matcher,token)
        tape.append(out,len(prompt)+i)
        past=clone_cache(out)
        for layer in past.layers:
            layer.keys=layer.keys.detach().contiguous().requires_grad_(True)
            layer.values=layer.values.detach().contiguous().requires_grad_(True)
        del row,out
    del past
    tape.seal()
    total=torch.tensor(terms,device=actor.device,dtype=torch.float32).sum()
    tolerance=max(.1,.002*sample.tokens)
    behavior_delta=abs(float(total)-sample.old_logprob)
    if not isfinite(behavior_delta) or behavior_delta>tolerance:
        raise ValueError(f"original cached likelihood differs: delta={behavior_delta} tolerance={tolerance}")
    score=total.detach().requires_grad_(True)
    loss=loss_for_logprob(score)
    if not torch.isfinite(loss):raise FloatingPointError("nonfinite cached cooperative loss")
    slope=torch.autograd.grad(loss,score)[0].detach()
    loss_value=float(loss.detach())
    carry=None;deltas=[]
    for i in reversed(range(sample.tokens)):
        if progress:progress("optimizer_cached_backward",sample.tokens-1-i,sample.tokens)
        past,leaves=(None,[]) if i==0 else tape.restore(i-1)
        row,out=actor._rollout_step(prompt,generated[:i],past)
        term=masked_term(actor,row,masks[i],generated[i])
        delta=abs(float(term.detach())-terms[i])
        deltas.append(delta)
        if not isfinite(delta) or fsum(deltas)>tolerance:
            raise ValueError("cached gradient recomputation likelihood differs")
        outputs=[term];grad_outputs=[slope.to(term)]
        state=cache_tensors(out)
        expected=tape.tensors_at(i)
        if len(state)!=len(expected) or any(v.shape!=e.shape for v,e in zip(state,expected,strict=True)):
            raise PermissionError("cached reverse state geometry differs")
        # Exact state equality is needed to evaluate the VJP at the actual
        # recorded forward state. This is a recomputation invariant, not an
        # additional policy quality gate.
        with torch.no_grad():
            if not bool(torch.stack([(v==e).all() for v,e in zip(state,expected,strict=True)]).all()):
                raise ValueError("cached gradient recomputation state differs")
        if carry is not None:
            if len(carry)!=len(state):raise PermissionError("cache adjoint roster differs")
            for value,adjoint in zip(state,carry,strict=True):
                if adjoint is None:continue
                if value.shape!=adjoint.shape or not value.requires_grad:
                    raise PermissionError("cache adjoint would be lost")
                outputs.append(value);grad_outputs.append(adjoint)
        # Exact vector-Jacobian product through both this token and ALL
        # downstream attention uses of its K/V state.
        torch.autograd.backward(outputs,grad_outputs)
        carry=[leaf.grad for leaf in leaves] if leaves else None
        del outputs,grad_outputs,state,expected,row,out,term,past,leaves
        if i<sample.tokens-1:
            del value,adjoint
    if progress:progress("optimizer_cached_backward",sample.tokens,sample.tokens)
    return loss_value,{"profile_ref":PROFILE_REF,"sample_ref":digest({"prompt":prompt,"generated":generated,
            "policy":sample.policy_ref,"grammar":sample.grammar_ref}),
        "tokens":sample.tokens,"original_logprob":sample.old_logprob,
        "cached_logprob":float(total),"absolute_delta":behavior_delta,"tolerance":tolerance,
        "recompute_absolute_delta_sum":fsum(deltas),"cache_tape_bytes":tape.bytes,
        "backward_executed":True}
