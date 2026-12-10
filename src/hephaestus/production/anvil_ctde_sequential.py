"""Exact original-role single-GPU composition; no allocation or promotion."""
from pathlib import Path
from hephaestus.schemas.anvil_ctde import ROLES,PolicyIdentity,digest
from hephaestus.production.anvil_ctde import load_certified_actor
from hephaestus.production.original_cuda_identity import verified_original_roles
from hephaestus.training.anvil_ctde_checkpoint import verify_checkpoint
from hephaestus.llm.anvil_ctde_prompt_date import freeze_sequential_template

class SequentialSpecialists:
    """Caller must provide an independently verified canonical offline cache
    and a manifest verifier; checkpoint root is private host-local storage.
    The original BF16 teacher is loaded only for admitted replay logits and released before gradient computation.
    """
    def __init__(self,*,registry_ref,adapter_source,bucket,adapter_cache,hf_cache,
                 checkpoint_root,verify_snapshot,device="cuda:0",reference_device="cuda:0",progress=None,checkpoint_verifier=verify_checkpoint):
        import torch
        if not str(device).startswith("cuda") or not torch.cuda.is_available():
            raise PermissionError("production sequential composition requires CUDA")
        if torch.cuda.device_count()!=1 or not torch.cuda.is_bf16_supported():
            raise PermissionError("exact single BF16-capable GPU required")
        self.stack,self.contract=verified_original_roles(registry_ref)
        self.source=dict(registry_ref=registry_ref,adapter_source=adapter_source,bucket=bucket,
                         adapter_cache=adapter_cache)
        roots=hf_cache if isinstance(hf_cache,dict) else {role:hf_cache for role in ROLES}
        if set(roots)!=set(ROLES):raise ValueError("exact five cache roots required")
        self.cache={role:Path(roots[role]).resolve(strict=True) for role in ROLES}
        self.root=Path(checkpoint_root).resolve()
        self.device=device;self.reference_device=reference_device;self.progress=progress;self.checkpoint_verifier=checkpoint_verifier
        self.initial={}
        self.snapshots={}
        for role in ROLES:
            spec=self.stack.resolve(role)
            snap=self.cache[role]/("models--"+spec.model_id.replace("/","--"))/"snapshots"/spec.revision
            if snap.resolve(strict=True)!=snap or verify_snapshot(role,spec,snap) is not True:
                raise PermissionError("unverified canonical snapshot: "+role)
            self.snapshots[role]=snap
            self.initial[role]=digest({"model_id":spec.model_id,"base_revision":spec.revision,
                   "adapter_sha256":spec.adapter.sha256,"update_mode":"full"})

    def __call__(self,identity,training):
        import torch
        role=identity.role
        if identity.checkpoint_ref==self.initial[role]:
            # Same merged FP32 starting policy in collection and optimization,
            # with BF16 autocast on the same CUDA path; no quantized rollout.
            actor=load_certified_actor(role,**self.source,hf_cache=self.cache[role],device=self.device,update_mode="full",
                                       reference_device=None)
            if actor.identity!=identity:raise PermissionError("initial policy differs")
        else:
            from hephaestus.llm.anvil_ctde_actor import HFCooperativeActor
            path=self.root/("policy-"+identity.checkpoint_ref[7:])
            manifest=self.checkpoint_verifier(path)
            if manifest["role"]!=role or digest(manifest)!=identity.checkpoint_ref:
                raise PermissionError("role checkpoint identity differs")
            profile=self.contract.profile(role)
            if profile["load_kind"]=="mistral3":
                from transformers import Mistral3ForConditionalGeneration,MistralCommonBackend
                model_class=Mistral3ForConditionalGeneration
                tokenizer=MistralCommonBackend.from_pretrained(self.snapshots[role])
            else:
                from transformers import AutoModelForCausalLM,AutoTokenizer
                model_class=AutoModelForCausalLM
                tokenizer=AutoTokenizer.from_pretrained(self.snapshots[role],local_files_only=True,
                                                         trust_remote_code=False)
            model,info=model_class.from_pretrained(path/"model",local_files_only=True,
                trust_remote_code=False,dtype=torch.float32,output_loading_info=True)
            if any(info.get(k) for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs")):
                raise ValueError("strict checkpoint loading failed: "+role)
            model.to(self.device)
            actor=HFCooperativeActor(model,tokenizer,identity,load_kind=profile["load_kind"])
        for name,param in actor.model.named_parameters():
            param.requires_grad_(training and "vision_tower" not in name and "multi_modal_projector" not in name)
        freeze_sequential_template(role,actor.tokenizer)
        actor.autocast_bf16=True
        if self.progress:actor.progress=lambda phase,done,total:self.progress(role,phase,done,total)
        if training:
            teacher=load_certified_actor(role,**self.source,hf_cache=self.cache[role],device=self.reference_device,update_mode="frozen")
            actor.reference=teacher.model
            actor.reference_device=torch.device(self.reference_device)
            actor.reference.eval()
            if any(p.requires_grad for p in actor.reference.parameters()):
                raise PermissionError("original teacher not frozen")
        actor.model.eval()
        return actor
