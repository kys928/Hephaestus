"""Reproduce the exact role-local sampling path on CPU with pinned native metadata.
Reduced random Mistral3 weights, no original weights or provider access.
"""
from pathlib import Path
from hashlib import sha256
from urllib.request import urlopen
import json,sys
ROOT=Path(__file__).resolve().parents[1]
def download(root):
    manifest=json.loads((ROOT/"configs/models/anvil_sequential_model_files.json").read_bytes())
    for role in ("diagnosis","planner"):
        item=manifest[role];folder=root/role;folder.mkdir(parents=True,exist_ok=False)
        for name,entry in item["files"].items():
            if "safetensors" in name:continue
            if Path(name).name!=name or entry["bytes"]>64*1024**2:raise ValueError("metadata bound")
            with urlopen(f"https://huggingface.co/{item['model_id']}/resolve/{item['revision']}/{name}",timeout=60) as stream:
                raw=stream.read(entry["bytes"]+1)
            assert len(raw)==entry["bytes"] and sha256(raw).hexdigest()==entry["sha256"]
            (folder/name).write_bytes(raw)
        print("PINNED_METADATA_VERIFIED="+role,flush=True)
def verify(root):
    import torch,math
    from transformers import AutoConfig,Mistral3ForConditionalGeneration,MistralCommonBackend,GenerationConfig
    from hephaestus.llm.anvil_ctde_actor import HFCooperativeActor
    from hephaestus.schemas.anvil_ctde import PolicyIdentity
    from anvil_ctde_gpu_worker import qualification_observation
    torch.set_num_threads(2)
    assert not torch.cuda.is_available()
    for role in ("diagnosis","planner"):
        path=root/role
        config=AutoConfig.from_pretrained(path,local_files_only=True,trust_remote_code=False)
        tc=config.text_config
        tc.hidden_size=64;tc.intermediate_size=128;tc.num_hidden_layers=2
        tc.num_attention_heads=2;tc.num_key_value_heads=1;tc.head_dim=32
        if hasattr(tc,"layer_types"):tc.layer_types=["full_attention"]*2
        vc=config.vision_config
        vc.hidden_size=64;vc.intermediate_size=128;vc.num_hidden_layers=1
        vc.num_attention_heads=2;vc.head_dim=32
        tokenizer=MistralCommonBackend.from_pretrained(path)
        torch.manual_seed(271828)
        model=Mistral3ForConditionalGeneration(config).to(torch.bfloat16).eval()
        model.generation_config=GenerationConfig.from_pretrained(path)
        actor=HFCooperativeActor(model,tokenizer,PolicyIdentity(role,"sha256:"+"a"*64),load_kind="mistral3")
        obs=qualification_observation(role)
        print("SAMPLING_PHASE="+role+"_prompt",flush=True)
        ids=actor.prompt_ids(obs)
        print("SAMPLING_PHASE="+role+"_grammar",flush=True)
        matcher=actor.grammar.matcher(obs)
        assert actor.grammar.mask(matcher,torch.device("cpu")).any()
        print("SAMPLING_PHASE="+role+"_rollout",flush=True)
        sample=actor.sample(obs,271828,max_tokens=192)
        print("SAMPLING_PHASE="+role+"_likelihood",flush=True)
        with torch.no_grad():lp=actor.logprob(obs,sample)
        error=abs(float(lp)-sample.old_logprob)
        tolerance=max(.1,.002*sample.tokens)
        row={"role":role,"prompt_tokens":len(ids),"generated_tokens":sample.tokens,"error":error,"tolerance":tolerance,"passed":math.isfinite(error) and error<=tolerance,"dtype":"bfloat16","original_weights":False}
        print("SAMPLING_BASELINE="+json.dumps(row,sort_keys=True),flush=True)
        # Baseline is an observation, not a requirement that random miniature
        # weights reproduce a real GPU numerical failure.
        assert math.isfinite(error)
        actor.likelihood_execution="matched_cached"
        with torch.no_grad():matched=actor.logprob(obs,sample)
        matched_error=abs(float(matched)-sample.old_logprob)
        assert math.isfinite(matched_error) and matched_error<=tolerance
        # Real differentiable cache replay, not an overwritten or detached score.
        short=actor.sample(obs,271828,max_tokens=24)
        lp=actor.logprob(obs,short)
        assert lp.requires_grad and abs(float(lp.detach())-short.old_logprob)<=max(.1,.002*short.tokens)
        lp.backward()
        gradients=[p.grad for p in model.parameters() if p.grad is not None]
        assert gradients and all(torch.isfinite(g).all() for g in gradients) and any(torch.count_nonzero(g)>0 for g in gradients)
        print("SAMPLING_MATCHED="+json.dumps({"role":role,"error":matched_error,"tolerance":tolerance,"gradient_replay_passed":True,"generated_tokens":sample.tokens,"original_weights":False},sort_keys=True),flush=True)
if __name__=="__main__":
    {"download":download,"verify":verify}[sys.argv[1]](Path(sys.argv[2]))
