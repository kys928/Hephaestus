"""Phi-family architecture qualification on CPU; random weights, no model download."""
from copy import deepcopy
import pytest
import torch
from transformers import Phi3Config, Phi3ForCausalLM
from hephaestus.llm.anvil_ctde_actor import HFCooperativeActor, PolicySample, schema_for
from hephaestus.schemas.anvil_ctde import PolicyIdentity, digest
from hephaestus.training.anvil_sequential import checkpoint_layers

class FixedGrammar:
    def matcher(self, observation):
        return []
    def mask(self, matcher, device):
        mask = torch.ones(32, dtype=torch.bool, device=device)
        mask[(len(matcher) + 17) % 32] = False
        return mask
    def consume(self, matcher, token):
        matcher.append(token)

def actor(model, identity, prompt, native):
    a = object.__new__(HFCooperativeActor)
    a.model = model
    a.model.eval()
    a.identity = identity
    a.device = torch.device("cpu")
    a.reference = None
    a.reference_device = None
    a.autocast_bf16 = False
    a.native_selected_logits = native
    a.grammar = FixedGrammar()
    a.dirty = False
    a.progress = None
    a.prompt_ids = lambda _: prompt
    a.likelihood_execution = "full_sequence"
    return a

@pytest.mark.parametrize("attention", ["eager", "sdpa"])
def test_phi3_checkpointed_masked_likelihood_against_fp32(attention):
    torch.manual_seed(173)
    config = Phi3Config(vocab_size=32, hidden_size=64, intermediate_size=128,
                        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                        max_position_embeddings=128, original_max_position_embeddings=128,
                        bos_token_id=1, eos_token_id=2, pad_token_id=0,
                        attention_dropout=0.0, residual_dropout=0.0, embd_pdrop=0.0)
    config._attn_implementation = attention
    reference = Phi3ForCausalLM(config).float().eval()
    identity = PolicyIdentity("judge", "sha256:" + "e" * 64)
    obs = {"role": "judge", "allowed_options": ["pass"], "visible_evidence": []}
    prompt = (1, 4, 7, 11, 6, 8)
    generated = (5, 9, 12, 3, 2)
    ids = torch.tensor([prompt + generated])
    raw = reference(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits[0].float()
    grammar = FixedGrammar()
    matcher = grammar.matcher(obs)
    expected = []
    for i, token in enumerate(generated):
        row = raw[len(prompt) + i - 1]
        allowed = grammar.mask(matcher, row.device)
        expected.append(torch.log_softmax(row.masked_fill(~allowed, float("-inf")), dim=-1)[token])
        grammar.consume(matcher, token)
    expected = torch.stack(expected)
    expected.sum().backward()
    sample = PolicySample({}, prompt, generated, float(expected.detach().sum()),
                          identity.checkpoint_ref, digest(schema_for(obs)), "eos")
    for native in (False, True):
        candidate = deepcopy(reference)
        candidate.zero_grad(set_to_none=True)
        a = actor(candidate, identity, prompt, native)
        assert checkpoint_layers(candidate) == 2
        terms = a.likelihood_terms(obs, sample)
        torch.testing.assert_close(terms, expected.detach(), rtol=1e-5, atol=1e-6)
        terms.sum().backward()
        for (name, p), (other, q) in zip(reference.named_parameters(), candidate.named_parameters(), strict=True):
            assert name == other
            assert p.grad is not None and q.grad is not None, name
            torch.testing.assert_close(p.grad, q.grad, rtol=5e-5, atol=2e-6, msg=name)
        comparison = a.compare_likelihood_paths(obs, sample)
        assert comparison["max_absolute_delta"] <= 1e-5
        assert abs(comparison["full_total"] - sample.old_logprob) <= 1e-5
        assert a.likelihood_execution == "full_sequence"
        assert not any(m.training for m in candidate.modules())
        print("PHI3_CPU_REFERENCE", attention, native, comparison["max_absolute_delta"])
