"""Explicit research-only CTDE composition and certified starting policy loader."""
from pathlib import Path
from hephaestus.schemas.anvil_ctde import PolicyIdentity,ROLES,digest
from hephaestus.production.original_cuda_identity import verified_original_roles

def load_certified_actor(role,*,registry_ref,adapter_source,bucket,adapter_cache,hf_cache,
                         device,update_mode,reference_device=None):
    """Load exact certified base/LoRA locally. No network, no Pod, no training.
    
    Full parameter mode merges the selected LoRA into an in-memory copy, and
    enables all language-model parameters (unused multimodal vision parameters
    remain frozen). LoRA mode updates only the selected adapter. A separate
    frozen teacher is required before optimization.
    """
    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from hephaestus.llm.certified_runtime import VerifiedRoleAdapters
    from hephaestus.llm.anvil_ctde_actor import HFCooperativeActor
    if role not in ROLES or update_mode not in ("frozen","lora","full"):
        raise ValueError("invalid certified actor loading mode")
    stack,contract=verified_original_roles(registry_ref)
    spec=stack.resolve(role); profile=contract.profile(role)
    adapter=VerifiedRoleAdapters(adapter_source,bucket,Path(adapter_cache)).materialize(spec)
    snap=snapshot_download(repo_id=spec.model_id,revision=spec.revision,
                           cache_dir=str(hf_cache),local_files_only=True)
    if Path(snap).name!=spec.revision:
        raise PermissionError("base snapshot revision mismatch")
    if profile["load_kind"]=="mistral3":
        from transformers import Mistral3ForConditionalGeneration,MistralCommonBackend
        tok=MistralCommonBackend.from_pretrained(snap)
        base=Mistral3ForConditionalGeneration.from_pretrained(snap,local_files_only=True,
              trust_remote_code=False,torch_dtype=torch.bfloat16 if str(device).startswith("cuda") and update_mode!="full" else torch.float32)
    else:
        from transformers import AutoModelForCausalLM,AutoTokenizer
        tok=AutoTokenizer.from_pretrained(snap,local_files_only=True,trust_remote_code=False)
        base=AutoModelForCausalLM.from_pretrained(snap,local_files_only=True,
              trust_remote_code=False,torch_dtype=torch.bfloat16 if str(device).startswith("cuda") and update_mode!="full" else torch.float32)
    model=PeftModel.from_pretrained(base,str(adapter),is_trainable=update_mode=="lora",local_files_only=True)
    if update_mode=="full":
        model=model.merge_and_unload()
        for name,param in model.named_parameters():
            param.requires_grad_("vision_tower" not in name and "multi_modal_projector" not in name)
    elif update_mode=="frozen":
        model.requires_grad_(False)
    model.to(device);model.eval()
    identity=PolicyIdentity(role,digest({"model_id":spec.model_id,"base_revision":spec.revision,
                                        "adapter_sha256":spec.adapter.sha256,"update_mode":update_mode}))
    teacher=None
    if update_mode!="frozen" and reference_device is not None:
        original=load_certified_actor(role,registry_ref=registry_ref,adapter_source=adapter_source,
            bucket=bucket,adapter_cache=adapter_cache,hf_cache=hf_cache,device=reference_device,update_mode="frozen")
        teacher=original.model
    return HFCooperativeActor(model,tok,identity,load_kind=profile["load_kind"],reference=teacher)
