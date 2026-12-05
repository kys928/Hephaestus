"""CPU actual pinned tokenizers + original role train-only replay. No weights."""
from hashlib import sha256
from pathlib import Path
import json
import sys
import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer,MistralCommonBackend
from hephaestus.production.original_cuda_identity import verified_original_roles,registry_digest
from hephaestus.schemas.anvil_ctde import ROLES,Action,digest
from hephaestus.llm.anvil_ctde_actor import Grammar,schema_for
from hephaestus.training.anvil_role_replay import OriginalRoleReplay

ROOT=Path(__file__).resolve().parents[1]
known=json.loads((ROOT/"configs/models/anvil_priority_model_files.json").read_bytes())
NAMES=["tokenizer.json","tokenizer_config.json","special_tokens_map.json","chat_template.jinja",
       "tekken.json","config.json","generation_config.json","vocab.json","merges.txt","tokenizer.model",
       "added_tokens.json","*.tiktoken"]
torch.set_num_threads(1)
assert not torch.cuda.is_available()
stack,contract=verified_original_roles(registry_digest())
for role in ROLES:
    spec=stack.resolve(role); profile=contract.profile(role)
    path=Path(snapshot_download(repo_id=spec.model_id,revision=spec.revision,
                            allow_patterns=NAMES,cache_dir=sys.argv[1]))
    assert path.name==spec.revision
    files={p.name:sha256(p.read_bytes()).hexdigest() for p in path.iterdir() if p.is_file()}
    if role in known:
        for name,value in files.items():
            if name in known[role]["files"]:assert value==known[role]["files"][name]["sha256"]
    tok=MistralCommonBackend.from_pretrained(path) if profile["load_kind"]=="mistral3" else AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
    cfg=json.loads((path/"config.json").read_text())
    size=cfg.get("text_config",cfg)["vocab_size"]
    gen=json.loads((path/"generation_config.json").read_text()) if (path/"generation_config.json").exists() else cfg
    eos=tok.eos_token_id
    configured=gen.get("eos_token_id",cfg.get("eos_token_id"))
    assert eos in (configured if isinstance(configured,list) else [configured]),(role,eos,configured)
    grammar=Grammar(tok,size,eos)
    observation={"role":role,"allowed_options":["pass","propose:align_tokenizer"] if role=="planner" else ["pass"],
                 "visible_evidence":{"tokenizer_audit":{},"validation_probe":{}}}
    action={"option":"propose:align_tokenizer" if role=="planner" else "pass",
            "rationale":'Measured evidence: "café", λ.',"evidence_refs":["tokenizer_audit"],
            "prediction":"lower" if role=="planner" else "inconclusive"}
    Action.parse(action,observation["allowed_options"],observation["visible_evidence"])
    text=json.dumps(action,ensure_ascii=False,separators=(",",":"))
    native=getattr(getattr(getattr(tok,"tokenizer",None),"instruct_tokenizer",None),"tokenizer",None)
    encode=(lambda t:native.encode(t,bos=False,eos=False)) if native is not None and hasattr(native,"id_to_byte_piece") else (lambda t:tok.encode(t,add_special_tokens=False))
    tokens=encode(text)
    matcher=grammar.matcher(observation)
    for i,token in enumerate(tokens):
        mask=grammar.mask(matcher,torch.device("cpu"))
        assert mask[token],(role,i,token,tok.decode(tokens[:i],skip_special_tokens=True))
        assert not mask[eos]
        grammar.consume(matcher,token)
    mask=grammar.mask(matcher,torch.device("cpu"))
    assert matcher.is_terminated() and mask.sum().item()==1 and mask[eos]
    grammar.consume(matcher,eos)
    # Verify actual original training-only tokenization, not certification.
    replay=OriginalRoleReplay(ROOT,role,contract,tok)
    assert replay.admits(replay.sample(2,271828))
    print("ANVIL_CTDE_TOKENIZER_QUALIFIED="+json.dumps({"role":role,"model_id":spec.model_id,
        "revision":spec.revision,"files":files,"vocab_size":size,"fixture_tokens":len(tokens),
        "replay_rows":len(replay.rows),"replay_manifest_ref":replay.manifest_ref,
        "replay_max_tokens":max(len(r["input_ids"]) for r in replay.rows),
        "grammar_ref":digest(schema_for(observation)),"weights_loaded":False},sort_keys=True),flush=True)
print("ANVIL_CTDE_FIVE_ROLE_TOKENIZERS_QUALIFIED=true",flush=True)
