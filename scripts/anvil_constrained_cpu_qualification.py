"""CPU-only qualification of real pinned Tekken bytes and the actual mask.

No specialist weights, GPU, provider credentials or training are used.
"""
from pathlib import Path
from hashlib import sha256
from copy import deepcopy
import json
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((ROOT / "configs/models/anvil_priority_model_files.json").read_bytes())
NAMES = ("tekken.json", "tokenizer_config.json", "special_tokens_map.json",
         "tokenizer.json", "chat_template.jinja", "config.json", "generation_config.json")

def download(destination):
    import urllib.request
    for role, spec in MANIFEST.items():
        folder = destination / role
        folder.mkdir(parents=True, exist_ok=True)
        for name in NAMES:
            evidence = spec["files"][name]
            url = f'https://huggingface.co/{spec["model_id"]}/resolve/{spec["revision"]}/{name}'
            with urllib.request.urlopen(url, timeout=60) as response:
                raw = response.read(evidence["bytes"] + 1)
            if len(raw) != evidence["bytes"] or sha256(raw).hexdigest() != evidence["sha256"]:
                raise ValueError(f"{role}/{name}: pinned tokenizer file digest differs")
            (folder / name).write_bytes(raw)
        print("ANVIL_TOKENIZER_BYTES_VERIFIED=" + role, flush=True)

def qualify(destination):
    import torch
    from transformers import MistralCommonBackend
    from hephaestus.llm.anvil_constrained_decoding import ScientificJsonConstraint, response_schema
    from hephaestus.llm.anvil_scientific_protocol import parse_for_stage
    from hephaestus.llm.role_contract import RoleMasteryContract
    from hephaestus.schemas.anvil_scientific import CONSTRAINED_STAGE

    torch.set_num_threads(1)
    assert not torch.cuda.is_available()
    contract = RoleMasteryContract.load(ROOT / "configs/models/hephaestus_role_mastery_runtime_v1.json")
    refs = ["sha256:" + str(i)*64 for i in (1,2,3)]

    for role in MANIFEST:
        folder = destination / role
        for name in NAMES:
            raw = (folder/name).read_bytes()
            assert sha256(raw).hexdigest() == MANIFEST[role]["files"][name]["sha256"]
        tokenizer = MistralCommonBackend.from_pretrained(str(folder))
        native = tokenizer.tokenizer.instruct_tokenizer.tokenizer
        cfg = json.loads((folder/"config.json").read_bytes())
        vocab_size = cfg["text_config"]["vocab_size"]
        eos = tokenizer.eos_token_id
        configured = json.loads((folder/"generation_config.json").read_bytes())["eos_token_id"]
        assert eos in (configured if isinstance(configured,list) else [configured])
        for round_two in (False, True):
            scope = refs[:3 if round_two else 2]
            schema = response_schema(contract,role,scope)
            start = time.monotonic()
            decoder = ScientificJsonConstraint(schema,tokenizer,vocab_size,1,eos)
            doc = {
                "decision": "inconclusive" if role=="diagnosis" else "collect_more_evidence",
                "action": "request_recheck",
                "primary_variable": "evidence" if role=="diagnosis" else "diagnostic_measurement",
                "confidence": 0.5,
                "evidence_refs": ["E2","E3"] if round_two else ["E2"],
                "uncertainties": ["Both mechanisms may coexist"],
                "rationale": 'Read-only fixture: "evidence" and café, λ.',
                "science": {
                    "procedure": "Compare readable inventory membership with returned identifiers.",
                    "metric": "Returned expected identifiers / expected readable identifiers",
                    "coverage_prediction": "Missing source identities account for omissions",
                    "retrieval_prediction": "Readable expected identities fail retrieval",
                    "inconclusive_if": "Unmatched population or unknown request identity",
                    "peer_response": ({"target":"P2" if role=="diagnosis" else "P1",
                                       "stance":"challenge","reason":"Test the proposed measurement"}
                                      if round_two else None),
                },
            }
            def encode(value):
                return native.encode(value,bos=False,eos=False)
            def raw(obj):
                return json.dumps(obj,ensure_ascii=False,separators=(",",":"))
            serialized = raw(doc)
            tokens = encode(serialized)
            assert tokenizer.decode(tokens,skip_special_tokens=True) == serialized
            # This exercises every actual next-token mask, not a string-only JSON parser.
            prefix = [tokenizer.bos_token_id]
            logits = torch.zeros((1,vocab_size))
            logits[0,eos] = 100
            for token in tokens:
                mask = decoder(torch.tensor([prefix]),logits)
                assert torch.isfinite(mask[0,token]), (role,round_two,len(prefix),token,
                    tokenizer.decode(prefix[1:],skip_special_tokens=True),native.id_to_byte_piece(token).hex())
                assert not torch.isfinite(mask[0,eos])
                assert not torch.isfinite(mask[0,decoder.special]).any()
                assert not torch.isfinite(mask[0,decoder.native_size:]).any()
                prefix.append(token)
            mask = decoder(torch.tensor([prefix]),logits)
            assert torch.isfinite(mask).sum().item() == 1
            assert mask.argmax(-1).item()==eos
            meta=decoder.finalize(tokens+[eos])
            assert meta["grammar_complete"] and meta["eos_seen"]
            assert parse_for_stage(contract,CONSTRAINED_STAGE,role,serialized,scope)
            # Reuse the compiled grammar, reset state without rebuilding vocabulary.
            def fresh():
                return decoder.xgr.GrammarMatcher(decoder.compiled,terminate_without_stop_token=True)
            def accepted(value):
                matcher=fresh()
                return all(matcher.accept_token(t) for t in encode(value)) and matcher.is_terminated()
            assert accepted(serialized)
            # Reproduce the original candidate's invalid rejection of escaped quotes.
            if role == "diagnosis" and not round_two:
                old_schema=deepcopy(schema)
                old_schema["properties"]["rationale"].update(minLength=1,maxLength=400)
                old=ScientificJsonConstraint(old_schema,tokenizer,vocab_size,1,eos)
                first_rejected=next((i for i,t in enumerate(tokens) if not old.matcher.accept_token(t)),None)
                assert first_rejected is not None
                print("ANVIL_OLD_BOUNDED_STRING_REJECTION="+json.dumps({
                    "token_index":first_rejected,"token_id":tokens[first_rejected],
                    "piece_hex":native.id_to_byte_piece(tokens[first_rejected]).hex(),
                    "prefix":tokenizer.decode(tokens[:first_rejected],skip_special_tokens=True)}),flush=True)
            assert not accepted(serialized+serialized)
            assert not accepted(serialized+" Note: extra output")
            assert not accepted(serialized[:-1])
            for bad in (["E1"],["E4"],["E2","E2"],["P1"]):
                altered=deepcopy(doc);altered["evidence_refs"]=bad
                assert not accepted(raw(altered)),bad
            altered=deepcopy(doc);altered["action"]="replace_or_mix_dataset"
            assert not accepted(raw(altered))
            altered=deepcopy(doc);del altered["science"]["metric"]
            assert not accepted(raw(altered))
            altered=deepcopy(doc);altered["science"]["peer_response"]=(
                {"target":"P1" if role=="diagnosis" else "P2","stance":"challenge","reason":"Wrong peer"}
                if round_two else {"target":"P1","stance":"challenge","reason":"No peer yet"})
            assert not accepted(raw(altered))
            print("ANVIL_CONSTRAINED_CPU_CASE="+json.dumps({
                "role":role,"round":2 if round_two else 1,"tokens":len(tokens),
                "schema_sha256":meta["schema_sha256"],"vocab_sha256":meta["vocab_sha256"],
                "vocab_size":vocab_size,"elapsed_seconds":time.monotonic()-start,
                "single_json_and_eos":True,"adversarial_masks_verified":True}),flush=True)
    print("ANVIL_PINNED_TEKKEN_CONSTRAINED_CPU_QUALIFIED=true",flush=True)

if __name__=="__main__":
    (download if sys.argv[1]=="download" else qualify)(Path(sys.argv[2]))
