"""Opt-in scientific JSON-only token constraint; no model/adapter updates.

The grammar constrains the response language, not its scientific truth. The
independent strict response parser remains the final admission boundary.
XGrammar is optional and version-pinned; unsupported backends fail closed.
"""
from hashlib import sha256
from importlib.metadata import version
from itertools import permutations
import json

from hephaestus.llm.anvil_scientific_protocol import ALLOWED_ACTIONS, PLANNER_DECISIONS
from hephaestus.schemas.anvil_scientific import DECODING_POLICY, aliases

ENGINE_VERSION = "0.1.23"


def response_schema(contract, role, refs):
    labels = tuple(aliases(refs))
    if role not in ALLOWED_ACTIONS:
        raise ValueError("constrained scientific role not supported")
    vocab = contract.profile(role)["vocabulary"]
    def text(maximum):
        # XGrammar 0.1.23 translates length-bounded strings into a character
        # class that excludes backslashes (including valid JSON escapes).
        # Use the standard JSON string grammar. Nonempty/length bounds remain
        # enforced by the independent scientific parser; do not constrain prose.
        return {"type": "string"}
    def obj(properties):
        return {"type": "object", "properties": properties,
                "required": list(properties), "additionalProperties": False}
    # Enumerate only visible, distinct aliases with at least one observation.
    evidence_options = [list(p) for size in range(1, len(labels)+1)
                        for p in permutations(labels, size) if any(x != "E1" for x in p)]
    peer = ({"type": "null"} if len(labels) == 2 else obj({
        "target": {"enum": ["P2" if role == "diagnosis" else "P1"]},
        "stance": {"enum": ["revise", "retain", "challenge"]},
        "reason": text(400),
    }))
    return obj({
        "decision": {"enum": sorted(PLANNER_DECISIONS) if role == "planner" else vocab["decision"]},
        "action": {"enum": sorted(ALLOWED_ACTIONS[role])},
        "primary_variable": {"enum": vocab["primary_variable"]},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "evidence_refs": {"enum": evidence_options},
        "uncertainties": {"type": "array", "items": text(120), "maxItems": 3},
        "rationale": text(400),
        "science": obj({
            "procedure": text(240), "metric": text(240),
            "coverage_prediction": text(240), "retrieval_prediction": text(240),
            "inconclusive_if": text(240), "peer_response": peer,
        }),
    })


def schema_bytes(schema):
    # Property order is a part of this grammar policy, not sorted JSON.
    return json.dumps(schema, ensure_ascii=False, separators=(",", ":")).encode()


def policy_identity(schema):
    return {"policy": DECODING_POLICY, "engine": "xgrammar",
            "engine_version": ENGINE_VERSION,
            "schema_sha256": sha256(schema_bytes(schema)).hexdigest()}


class ScientificJsonConstraint:
    """One generation, one batch, exact raw Tekken bytes, one complete JSON object."""

    def __init__(self, schema, tokenizer, vocab_size, prompt_length, eos_id):
        import torch
        import xgrammar as xgr
        from mistral_common.tokens.tokenizers.tekken import Tekkenizer
        if version("xgrammar") != ENGINE_VERSION:
            raise RuntimeError("unqualified constrained-decoding engine version")
        native = getattr(getattr(tokenizer, "tokenizer", None), "instruct_tokenizer", None)
        native = getattr(native, "tokenizer", None)
        if not isinstance(native, Tekkenizer):
            raise RuntimeError("constrained v3 requires the pinned native Tekken tokenizer")
        if not 0 <= eos_id < native.n_words <= vocab_size or not native.is_special(eos_id):
            raise ValueError("EOS or tokenizer/logits vocabulary mismatch")
        if tokenizer.eos_token_id != eos_id:
            raise ValueError("model and tokenizer EOS identity differ")
        self.vocab_size = vocab_size
        self.prompt_length = prompt_length
        self.eos_id = eos_id
        self.seen = []
        self.eos_seen = False
        self.xgr = xgr
        self.special = [i for i in range(native.n_words) if native.is_special(i)]
        # Never use decode([id]) for byte-fallback tokens: it can replace partial
        # UTF-8 bytes with U+FFFD. Native byte pieces retain exact token identity.
        vocab = [b"" if native.is_special(i) else native.id_to_byte_piece(i)
                 for i in range(native.n_words)]
        digest = sha256()
        for piece in vocab:
            digest.update(len(piece).to_bytes(4, "big"))
            digest.update(piece)
        self.identity = {**policy_identity(schema), "vocab_sha256": digest.hexdigest(),
                         "vocab_size": vocab_size, "eos_id": eos_id}
        info = xgr.TokenizerInfo(vocab, vocab_size=vocab_size, stop_token_ids=[eos_id])
        compiled = xgr.GrammarCompiler(info).compile_json_schema(
            schema_bytes(schema).decode(), any_whitespace=False, separators=(",", ":"),
            strict_mode=True)
        self.compiled = compiled
        self.matcher = xgr.GrammarMatcher(compiled, terminate_without_stop_token=True)
        self.mask = xgr.allocate_token_bitmask(1, vocab_size)
        self.positions = torch.arange(vocab_size, dtype=torch.int64)
        self.native_size = native.n_words

    def _consume(self, tokens):
        if tokens[:len(self.seen)] != self.seen:
            raise RuntimeError("constrained generation prefix changed")
        for token in tokens[len(self.seen):]:
            if self.eos_seen:
                raise RuntimeError("token after constrained EOS")
            if self.matcher.is_terminated():
                if token != self.eos_id:
                    raise RuntimeError("token after complete JSON object")
                self.eos_seen = True
            elif (token == self.eos_id or token >= self.native_size or token < 0
                  or token in self.special or not self.matcher.accept_token(token)):
                raise RuntimeError("token outside scientific JSON grammar")
            self.seen.append(token)

    def __call__(self, input_ids, scores):
        import torch
        if input_ids.shape[0] != 1 or tuple(scores.shape) != (1, self.vocab_size):
            raise ValueError("constrained decoder requires one exact-vocabulary sequence")
        self._consume(input_ids[0, self.prompt_length:].tolist())
        if self.eos_seen:
            raise RuntimeError("generation requested after constrained EOS")
        if self.matcher.is_terminated():
            allowed = torch.zeros(self.vocab_size, dtype=torch.bool)
            allowed[self.eos_id] = True
        else:
            self.matcher.fill_next_token_bitmask(self.mask)
            # Unpack the CPU grammar bitmask explicitly. This uses the existing
            # Torch backend, not an additional Triton/CUDA JIT kernel.
            allowed = ((self.mask[0, self.positions // 32] >> (self.positions % 32)) & 1).bool()
            allowed[self.special] = False
            allowed[self.native_size:] = False
        masked = scores.masked_fill(~allowed.to(scores.device).unsqueeze(0), float("-inf"))
        if not torch.isfinite(masked).any().item():
            raise RuntimeError("no finite allowed token in scientific JSON grammar")
        return masked

    def finalize(self, ids):
        self._consume(list(ids))
        return {**self.identity, "grammar_complete": bool(self.matcher.is_terminated()),
                "eos_seen": self.eos_seen, "token_count": len(ids)}


def verify_constraint_metadata(contract, doc):
    """Cold reviewer independently reconstructs policy, schema and termination.

    This is not a replay of GPU logits or hardware attestation.
    """
    meta = doc.get("execution", {}).get("constraint")
    ids = doc.get("execution", {}).get("generated_token_ids")
    expected = policy_identity(response_schema(contract, doc["role"], doc["evidence_refs"]))
    if not isinstance(meta, dict) or any(meta.get(k) != v for k,v in expected.items()):
        raise ValueError("constrained receipt grammar identity differs")
    eos = meta.get("eos_id")
    size = meta.get("vocab_size")
    vocab_hash = meta.get("vocab_sha256")
    if (type(eos) is not int or type(size) is not int or not 0 <= eos < size
            or not isinstance(vocab_hash, str) or len(vocab_hash) != 64
            or any(c not in "0123456789abcdef" for c in vocab_hash)
            or not isinstance(ids, list) or not ids or any(type(i) is not int or not 0 <= i < size for i in ids)
            or meta.get("token_count") != len(ids)
            or type(meta.get("grammar_complete")) is not bool
            or type(meta.get("eos_seen")) is not bool
            or meta["eos_seen"] != (ids[-1] == eos)
            or eos in ids[:-1]
            or meta["eos_seen"] != (doc.get("finish_reason") == "eos")
            or (meta["eos_seen"] and not meta["grammar_complete"])):
        raise ValueError("constrained receipt termination or token provenance differs")
    return meta
