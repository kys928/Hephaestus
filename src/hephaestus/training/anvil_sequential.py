"""One-specialist-at-a-time full-language-parameter CTDE execution.

The actor factory must load exactly the requested immutable identity. No
provider, quantization, cooperative adapters, or fallback is authorized here.
"""
from pathlib import Path
import gc
from contextlib import nullcontext
from hephaestus.llm.anvil_judge_fp32_candidate import PROFILE_REF,judge_fp32

# Prospective exploratory training contract, not a rewrite of V5/V6 evidence.
TRAINING_RUNTIME={"schema":"anvil.ctde-training-runtime.v2","judge_profile_ref":PROFILE_REF,
    "minimum_natural_eos_tokens":None,"likelihood_tolerance":"max(0.1, 0.002 * tokens)",
    "require_admitted_replay":True,"require_actual_updates":True,"protected_evaluation":False,
    "production_promotion":False}
from hephaestus.schemas.anvil_ctde import PolicyIdentity,digest
from hephaestus.training.anvil_ctde import optimize_role
from hephaestus.training.anvil_ctde_checkpoint import save_role_checkpoint,verify_checkpoint

TRAINING_RUNTIME_REF=digest(TRAINING_RUNTIME)

def cpu_optimizer_bytes(optimizer):
    if callable(getattr(optimizer,"moment_bytes",None)):return optimizer.moment_bytes()
    import torch
    values=[v for state in optimizer.cpu.state.values() for v in state.values() if isinstance(v,torch.Tensor)]
    if any(v.device.type!="cpu" for v in values):raise RuntimeError("optimizer moments escaped CPU")
    return sum(v.numel()*v.element_size() for v in values)

class CPUAdamW:
    """FP32 model masters remain on the execution device. Only AdamW moments
    persist on CPU; one parameter and gradient are staged at a time after the
    existing global gradient clipping. No second resident copy of the model.
    """
    def __init__(self,model,*,lr=1e-6,betas=(.9,.999),eps=1e-8,weight_decay=.01):
        import torch
        named=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
        if not named or any(p.dtype!=torch.float32 for _,p in named):
            raise ValueError("CPU AdamW requires FP32 trainable parameters")
        self.names=[n for n,_ in named]
        self.params=[p for _,p in named]
        self.masters=[torch.nn.Parameter(torch.empty(0,dtype=torch.float32)) for _ in self.params]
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
                if p.grad is None:continue
                m.data=p.detach().to("cpu",copy=True)
                m.grad=p.grad.detach().to("cpu",copy=True)
                p.grad=None
                # AdamW has no cross-parameter dependency after global clipping.
                # Other placeholders have no gradient and are not updated.
                self.cpu.step()
                if not bool(torch.isfinite(m).all()):
                    raise FloatingPointError("nonfinite CPU master weights")
                self.changed_parameters+=int(torch.count_nonzero(p.detach().cpu()!=m.detach()))
                p.copy_(m,non_blocking=False)
                m.grad=None
                m.data=torch.empty(0,dtype=torch.float32)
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
        def forward(*args,_original=original,_layer=layer,**kwargs):
            if not torch.is_grad_enabled():
                return _original(*args,**kwargs)
            if kwargs.get("past_key_values") is not None:
                from hephaestus.llm.anvil_cached_replay import checkpoint_cached_layer
                return checkpoint_cached_layer(_layer,_original,args,kwargs)
            return checkpoint(_original,*args,use_reentrant=False,**kwargs)
        layer.forward=forward
    return len(layers)

def tensor_fingerprint(value):
    """Streaming exact tensor/metadata commitment; independent of torch.save encoding."""
    import torch
    from hashlib import sha256
    h=sha256()
    def visit(x):
        if isinstance(x,torch.Tensor):
            flat=x.detach().contiguous().reshape(-1)
            h.update(str((tuple(x.shape),str(x.dtype))).encode())
            # Hash in bounded contiguous slices; do not stage a whole giant
            # embedding or output projection on host just to fingerprint it.
            cap=max(1,(16*1024**2)//x.element_size())
            for start in range(0,flat.numel(),cap):
                t=flat[start:start+cap].cpu()
                h.update(memoryview(t.view(torch.uint8).numpy()))
        elif isinstance(x,dict):
            h.update(b"{")
            for key in sorted(x,key=lambda k:(type(k).__name__,repr(k))):
                visit(key);visit(x[key])
            h.update(b"}")
        elif isinstance(x,(tuple,list)):
            h.update(b"[")
            for item in x:visit(item)
            h.update(b"]")
        else:h.update(repr((type(x).__name__,x)).encode())
    visit(value)
    return "sha256:"+h.hexdigest()

class LazyPolicy:
    def __init__(self,runtime,identity):
        self.runtime=runtime
        self.identity=identity
        self.dirty=False
    def sample(self,observation,seed,max_tokens):
        return self.runtime.sample(self.identity,observation,seed,max_tokens)

class SequentialRuntime:
    def __init__(self,root,*,load_actor,execution_ref,adamw=None,activation_checkpointing=True,verify_reload=False,report=None,checkpoint_verifier=verify_checkpoint,training_runtime_ref=None,optimizer_factory=None,optimizer_profile_ref=None):
        self.root=Path(root).resolve()
        self.root.mkdir(parents=True,exist_ok=True)
        self.load_actor=load_actor
        self.adamw=dict(adamw or {"lr":1e-6})
        self.activation_checkpointing=bool(activation_checkpointing)
        self.verify_reload=bool(verify_reload)
        if training_runtime_ref not in (None,TRAINING_RUNTIME_REF):raise PermissionError("unknown training runtime profile")
        if training_runtime_ref and not self.activation_checkpointing:raise PermissionError("qualified Judge requires checkpointing")
        self.training_runtime_ref=training_runtime_ref
        binding={"schema":"anvil.ctde-sequential-runtime.v1","execution_ref":execution_ref,
                         "adamw":self.adamw,"activation_checkpointing":self.activation_checkpointing,
                         "verify_reload":self.verify_reload}
        if training_runtime_ref:binding["training_runtime_ref"]=training_runtime_ref
        if (optimizer_factory is None)!=(optimizer_profile_ref is None):
            raise PermissionError("optimizer factory/profile must be bound together")
        self.optimizer_factory=optimizer_factory or CPUAdamW
        self.optimizer_profile_ref=optimizer_profile_ref
        if optimizer_profile_ref:binding["optimizer_profile_ref"]=optimizer_profile_ref
        self.ref=digest(binding)
        self._active=None;self.report=report or (lambda role,phase:None);self.checkpoint_verifier=checkpoint_verifier

    def policy(self,role,ref):
        return LazyPolicy(self,PolicyIdentity(role,ref))

    def path(self,identity):
        return self.root/("policy-"+identity.checkpoint_ref[7:])

    def verify(self,identity):
        manifest=self.checkpoint_verifier(self.path(identity))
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
        self.report(identity.role,"load")
        actor=self.load_actor(identity,training)
        if actor.identity!=identity or getattr(actor,"dirty",False):
            raise PermissionError("actor loader returned a different or dirty policy")
        return actor

    def sample(self,identity,observation,seed,max_tokens):
        if self._active is None or self._active.identity!=identity:
            self._active=self._load(identity,False)
        self.report(identity.role,"rollout")
        with self._profile(self._active):
            return self._active.sample(observation,seed,max_tokens=max_tokens)

    def _profile(self,actor):
        if self.training_runtime_ref and actor.identity.role=="judge":return judge_fp32(actor)
        return nullcontext()

    def _checkpoint_sealed(self,checkpoint,receipt,expected):
        """Optional manual durability hook, before cold reload."""
        return None

    def _optimize(self,actor,optimizer,records,replay,rows):
        return optimize_role(actor,optimizer,records,rows,replay_admission=replay.admits)

    def update(self,identity,records,replay,rows,*,restore_optimizer):
        import torch
        if not records or not rows or not replay.admits(rows):
            raise PermissionError("admitted replay and on-policy records required")
        self.release()
        actor=None;optimizer=None;state=None
        if torch.cuda.is_available():torch.cuda.reset_peak_memory_stats()
        try:
            if restore_optimizer:self.verify(identity)
            actor=self._load(identity,True)
            if self.activation_checkpointing:
                layers=checkpoint_layers(actor.model)
            else:layers=0
            teacher_cache_bytes=actor.cache_reference_rows(rows) if hasattr(actor,"cache_reference_rows") else 0
            gc.collect()
            if torch.cuda.is_available():torch.cuda.empty_cache()
            optimizer=self.optimizer_factory(actor.model,**self.adamw)
            bounded=callable(getattr(optimizer,"checkpoint_fingerprint",None))
            if restore_optimizer:
                if bounded:optimizer.load_checkpoint(self.path(identity))
                else:
                    state=torch.load(self.path(identity)/"optimizer.pt",map_location="cpu",weights_only=True)
                    optimizer.load_state_dict(state)
                    state=None
            self.report(identity.role,"optimizer")
            # Teacher cache uses the original BF16 semantics above. Keep the
            # Judge profile active across replay AND checkpoint recomputation
            # and the actual optimizer step, not merely the forward pass.
            with self._profile(actor):
                receipt=self._optimize(actor,optimizer,records,replay,rows)
            if self.training_runtime_ref:
                receipt.update(training_runtime_ref=self.training_runtime_ref,
                    judge_profile_ref=PROFILE_REF if identity.role=="judge" else None,
                    optimizer_cpu_tensor_bytes=cpu_optimizer_bytes(optimizer),
                    peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved() if torch.cuda.is_available() else 0)
            receipt.update(role_replay_manifest_ref=replay.manifest_ref,
                           changed_parameters=optimizer.changed_parameters,
                           activation_checkpoint_layers=layers,
                           optimizer_device="cpu",teacher_cache_bytes=teacher_cache_bytes,
                           peak_cuda_allocated_bytes=(torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0))
            if bounded:
                receipt.update(optimizer_profile_ref=self.optimizer_profile_ref,
                    optimizer_storage="sharded_local_fp32",optimizer_workers=optimizer.workers_used,
                    optimizer_cpu_tensor_bytes=optimizer.moment_bytes(),
                    optimizer_resident_full_moments=False)
            expected=(tensor_fingerprint(actor.model.state_dict()),
                optimizer.checkpoint_fingerprint() if bounded else tensor_fingerprint(optimizer.state_dict())) if self.verify_reload else None
            self.report(identity.role,"checkpoint_save")
            checkpoint=save_role_checkpoint(self.root,actor,optimizer,receipt,reuse_identical=True)
            if checkpoint["policy_ref"]==identity.checkpoint_ref:
                raise RuntimeError("update did not publish a new checkpoint")
            if expected is not None:
                optimizer_class=type(optimizer)
                if bounded:optimizer.close()
                del actor,optimizer
                actor=None;optimizer=None
                self.release()
                self._checkpoint_sealed(checkpoint,receipt,expected)
                self.report(identity.role,"checkpoint_restore")
                updated=PolicyIdentity(identity.role,checkpoint["policy_ref"])
                self.verify(updated)
                # Cold verification needs weights, not a second frozen teacher
                # or a full 66 GiB resident optimizer state.
                actor=self._load(updated,not bounded)
                actor.reference=None
                if bounded:
                    model_observed=tensor_fingerprint(actor.model.state_dict())
                    # Never keep a reloaded model resident while mmap-reading
                    # the complete optimizer. These are independent proofs.
                    del actor
                    actor=None
                    self.release()
                    observed=(model_observed,optimizer_class.verify_checkpoint(self.path(updated)))
                else:
                    optimizer=CPUAdamW(actor.model,**self.adamw)
                    state=torch.load(self.path(updated)/"optimizer.pt",map_location="cpu",weights_only=True)
                    optimizer.load_state_dict(state)
                    state=None
                    observed=(tensor_fingerprint(actor.model.state_dict()),tensor_fingerprint(optimizer.state_dict()))
                if observed!=expected:raise RuntimeError("cold checkpoint state differs from updated tensors")
                checkpoint["cold_reload_verified"]=True
                checkpoint["tensor_fingerprints"]={"model":expected[0],"optimizer":expected[1]}
            if self.training_runtime_ref:
                print("ANVIL_TRAINING_ROLE_UPDATE="+__import__("json").dumps({"role":identity.role,"receipt":receipt,"checkpoint_ref":checkpoint["policy_ref"]},sort_keys=True),flush=True)
            self.report(identity.role,"complete")
            return receipt,checkpoint
        finally:
            if optimizer is not None and callable(getattr(optimizer,"close",None)):optimizer.close()
            del actor,optimizer,state
            self.release()
