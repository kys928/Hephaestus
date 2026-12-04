"""One-specialist-at-a-time full-language-parameter CTDE execution.

The actor factory must load exactly the requested immutable identity. No
provider, quantization, cooperative adapters, or fallback is authorized here.
"""
from pathlib import Path
import gc
from hephaestus.schemas.anvil_ctde import PolicyIdentity,digest
from hephaestus.training.anvil_ctde import optimize_role
from hephaestus.training.anvil_ctde_checkpoint import save_role_checkpoint,verify_checkpoint

class CPUAdamW:
    """FP32 master parameters and AdamW moments on CPU; GPU gradients clipped
    by the existing CTDE objective before transfer. Explicit, unsharded,
    synchronous reference implementation (not a throughput-optimized kernel).
    """
    def __init__(self,model,*,lr=1e-6,betas=(.9,.999),eps=1e-8,weight_decay=.01):
        import torch
        named=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
        if not named or any(p.dtype!=torch.float32 for _,p in named):
            raise ValueError("CPU AdamW requires FP32 trainable parameters")
        self.names=[n for n,_ in named]
        self.params=[p for _,p in named]
        self.masters=[torch.nn.Parameter(p.detach().to("cpu",copy=True)) for p in self.params]
        self.cpu=torch.optim.AdamW(self.masters,lr=lr,betas=betas,eps=eps,
                                   weight_decay=weight_decay,foreach=False,fused=False)
        self.param_groups=[{"params":self.params}]
        self.changed_parameters=0

    def zero_grad(self,set_to_none=True):
        for p in self.params:
            if set_to_none:p.grad=None
            elif p.grad is not None:p.grad.zero_()
        self.cpu.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        return {"schema":"anvil.ctde-cpu-adamw.v1","names":self.names,
                "optimizer":self.cpu.state_dict()}

    def load_state_dict(self,state):
        if state.get("schema")!="anvil.ctde-cpu-adamw.v1" or state.get("names")!=self.names:
            raise ValueError("offloaded optimizer parameter identity differs")
        self.cpu.load_state_dict(state["optimizer"])

    def step(self):
        import torch
        self.changed_parameters=0
        with torch.no_grad():
            for p,m in zip(self.params,self.masters,strict=True):
                m.grad=None if p.grad is None else p.grad.detach().to("cpu",copy=True)
                p.grad=None
            self.cpu.step()
            for p,m in zip(self.params,self.masters,strict=True):
                if not bool(torch.isfinite(m).all()):
                    raise FloatingPointError("nonfinite CPU master weights")
                if not torch.equal(p.detach().cpu(),m.detach()):
                    self.changed_parameters+=p.numel()
                p.copy_(m,non_blocking=False)
                m.grad=None
        if not self.changed_parameters:
            raise RuntimeError("no actual specialist parameter changed")

def checkpoint_layers(model):
    """Checkpoint explicit transformer layers while retaining eval-mode dropout
    semantics. HF's training-only checkpoint switch is insufficient here.
    """
    import torch
    from torch.utils.checkpoint import checkpoint
    from hephaestus.training.anvil_distributed import transformer_layers
    layers=transformer_layers(model)
    if not layers:raise ValueError("empty layer checkpoint partition")
    for layer in layers:
        original=layer.forward
        def forward(*args,_original=original,**kwargs):
            if not torch.is_grad_enabled():
                return _original(*args,**kwargs)
            return checkpoint(_original,*args,use_reentrant=False,**kwargs)
        layer.forward=forward
    return len(layers)

class LazyPolicy:
    def __init__(self,runtime,identity):
        self.runtime=runtime
        self.identity=identity
        self.dirty=False
    def sample(self,observation,seed,max_tokens):
        return self.runtime.sample(self.identity,observation,seed,max_tokens)

class SequentialRuntime:
    def __init__(self,root,*,load_actor,execution_ref,adamw=None,activation_checkpointing=True):
        self.root=Path(root).resolve()
        self.root.mkdir(parents=True,exist_ok=True)
        self.load_actor=load_actor
        self.adamw=dict(adamw or {"lr":1e-6})
        self.activation_checkpointing=bool(activation_checkpointing)
        self.ref=digest({"schema":"anvil.ctde-sequential-runtime.v1","execution_ref":execution_ref,
                         "adamw":self.adamw,"activation_checkpointing":self.activation_checkpointing})
        self._active=None

    def policy(self,role,ref):
        return LazyPolicy(self,PolicyIdentity(role,ref))

    def path(self,identity):
        return self.root/("policy-"+identity.checkpoint_ref[7:])

    def verify(self,identity):
        manifest=verify_checkpoint(self.path(identity))
        if manifest["role"]!=identity.role or digest(manifest)!=identity.checkpoint_ref:
            raise PermissionError("checkpoint role or identity differs")
        return manifest

    def release(self):
        import torch
        self._active=None
        gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()

    def _load(self,identity,training):
        self.release()
        actor=self.load_actor(identity,training)
        if actor.identity!=identity or getattr(actor,"dirty",False):
            raise PermissionError("actor loader returned a different or dirty policy")
        return actor

    def sample(self,identity,observation,seed,max_tokens):
        if self._active is None or self._active.identity!=identity:
            self._active=self._load(identity,False)
        return self._active.sample(observation,seed,max_tokens=max_tokens)

    def update(self,identity,records,replay,rows,*,restore_optimizer):
        import torch
        self.release()
        actor=None;optimizer=None;state=None
        try:
            if restore_optimizer:self.verify(identity)
            actor=self._load(identity,True)
            if self.activation_checkpointing:
                layers=checkpoint_layers(actor.model)
            else:layers=0
            optimizer=CPUAdamW(actor.model,**self.adamw)
            if restore_optimizer:
                state=torch.load(self.path(identity)/"optimizer.pt",map_location="cpu",weights_only=True)
                optimizer.load_state_dict(state)
                state=None
            if torch.cuda.is_available():torch.cuda.reset_peak_memory_stats()
            receipt=optimize_role(actor,optimizer,records,rows,replay_admission=replay.admits)
            receipt.update(role_replay_manifest_ref=replay.manifest_ref,
                           changed_parameters=optimizer.changed_parameters,
                           activation_checkpoint_layers=layers,
                           optimizer_device="cpu",
                           peak_cuda_allocated_bytes=(torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0))
            checkpoint=save_role_checkpoint(self.root,actor,optimizer,receipt,reuse_identical=True)
            if checkpoint["policy_ref"]==identity.checkpoint_ref:
                raise RuntimeError("update did not publish a new checkpoint")
            return receipt,checkpoint
        finally:
            del actor,optimizer,state
            self.release()
