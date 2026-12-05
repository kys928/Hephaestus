"""Opt-in constrained response contract; independent parsing remains mandatory."""
from dataclasses import replace
from hashlib import sha256
import json
import pytest
from hephaestus.llm.anvil_constrained_decoding import response_schema, policy_identity
from hephaestus.llm.anvil_scientific_protocol import receipt_fields, parse_for_stage
from hephaestus.llm.inference_receipts import verify_inference_receipt
from hephaestus.schemas.anvil_scientific import (
    CONSTRAINED_STAGE, CONSTRAINED_INVESTIGATION, DECODING_POLICY, PROTOCOL, uses_constrained, uses_v2,
)
from hephaestus.control.anvil_live import publish
from hephaestus.storage.filesystem import FileSystemArtifactStore
from test_anvil_scientific_protocol import task, contract, answer, REFS

@pytest.mark.parametrize("role", ["diagnosis", "planner"])
@pytest.mark.parametrize("round_two", [False, True])
def test_schema_limits_only_structure(role, round_two):
    t = replace(task(round_two, role), stage_name=CONSTRAINED_STAGE)
    schema = response_schema(contract(), role, [e.ref for e in t.evidence])
    assert list(schema["properties"]) == ["decision","action","primary_variable","confidence",
                                          "evidence_refs","uncertainties","rationale","science"]
    options = schema["properties"]["evidence_refs"]["enum"]
    assert ["E2"] in options and ["E1"] not in options and ["E2","E2"] not in options
    assert (["E3"] in options) == round_two
    peer = schema["properties"]["science"]["properties"]["peer_response"]
    assert peer == {"type": "null"} if not round_two else peer["properties"]["target"]["enum"] == ["P2" if role=="diagnosis" else "P1"]
    assert "procedure" in schema["properties"]["science"]["properties"]
    assert "enum" not in schema["properties"]["science"]["properties"]["procedure"]
    assert receipt_fields(t)["decoding_policy"] == DECODING_POLICY
    assert "decoding_policy" not in receipt_fields(task(round_two,role))

def test_versioned_opt_in_only():
    plan = {"schema":"anvil.dispatch.v3", "investigation":CONSTRAINED_INVESTIGATION,
            "response_protocol":PROTOCOL, "decoding_policy":DECODING_POLICY}
    assert uses_constrained(plan) and uses_v2(plan)
    with pytest.raises(ValueError):
        uses_constrained(dict(plan,schema="anvil.dispatch.v2"))
    with pytest.raises(ValueError):
        uses_constrained(dict(plan,decoding_policy="arbitrary"))

def test_receipt_replay_and_length_rejection(tmp_path):
    t = replace(task(),stage_name=CONSTRAINED_STAGE)
    c = contract()
    raw = json.dumps(answer(),separators=(",",":"))
    prompt = c.prompt(t)
    meta = {**policy_identity(response_schema(c,t.role,REFS[:2])),
            "vocab_size":100,"eos_id":2,"vocab_sha256":"a"*64,
            "grammar_complete":True,"eos_seen":True,"token_count":2}
    doc = dict(**receipt_fields(t),role=t.role,stage_name=t.stage_name,status="accepted",
               prompt=prompt,prompt_sha256=sha256(prompt.encode()).hexdigest(),
               raw_output=raw,output_sha256=sha256(raw.encode()).hexdigest(),evidence_refs=REFS[:2],
               execution={"constraint":meta,"generated_token_ids":[12,2]},finish_reason="eos",
               answer=parse_for_stage(c,t.stage_name,t.role,raw,REFS[:2]).to_dict())
    store = FileSystemArtifactStore(tmp_path/"objects")
    assert verify_inference_receipt(store,publish(store,doc),c)["answer"]==doc["answer"]
    altered = dict(doc, execution={"constraint":dict(meta,schema_sha256="b"*64),"generated_token_ids":[12,2]})
    with pytest.raises(ValueError,match="grammar identity"):
        verify_inference_receipt(store,publish(store,altered),c)
    incomplete = dict(doc,status="rejected",finish_reason="length",
                      execution={"constraint":dict(meta,grammar_complete=False,eos_seen=False,token_count=1),"generated_token_ids":[12]},
                      error="constrained generation ended before complete JSON and EOS")
    del incomplete["answer"]
    assert verify_inference_receipt(store,publish(store,incomplete),c)["status"]=="rejected"
    with pytest.raises(ValueError,match="complete JSON and EOS"):
        verify_inference_receipt(store,publish(store,dict(incomplete,status="accepted",answer=doc["answer"])),c)
    # No last-reasoning-marker projection in the constrained response.
    with pytest.raises(ValueError):
        parse_for_stage(c,t.stage_name,t.role,"[/THINK]"+raw,REFS[:2])
