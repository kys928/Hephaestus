"""Scientific v2 CPU contract tests, not evidence of real model reasoning."""
import json
from hashlib import sha256
from pathlib import Path
import pytest
from hephaestus.control.anvil_live import publish, publish_frozen_inputs
from hephaestus.llm.anvil_scientific_protocol import parse_for_stage, receipt_fields
from hephaestus.llm.inference_receipts import verify_inference_receipt
from hephaestus.llm.role_contract import RoleTask, RoleEvidence
from hephaestus.production.original_cuda_identity import verified_original_roles
from hephaestus.schemas.anvil_scientific import STAGE, aliases
from hephaestus.storage.filesystem import FileSystemArtifactStore
from hephaestus.storage.verified import canonical_bytes

ROOT=Path(__file__).resolve().parents[1]
BUNDLE=json.loads((ROOT/"configs/research/anvil_diagnosis_planner_scientific_v2.json").read_bytes())
REFS=BUNDLE["plan"]["document"]["material_refs"]

def task(round_two=False, role="planner"):
    return RoleTask(role,"fixture context",tuple(RoleEvidence(row["ref"],row["document"]["kind"]+": "+row["document"]["text"])
          for row in BUNDLE["materials"][:3 if round_two else 2]),"fixture","fixture",STAGE)

def contract():
    return verified_original_roles(BUNDLE["plan"]["document"]["registry_ref"])[1]

def answer(round_two=False):
    return {"decision":"collect_more_evidence","action":"request_recheck","primary_variable":"diagnostic_measurement",
            "confidence":0.5,"evidence_refs":["E2","E3"] if round_two else ["E2"],
            "uncertainties":["Both causes may coexist"],"rationale":"Fixture, not a measured result.",
            "science":{"procedure":"Compare read-only inventory membership against returned retrieval identities.",
                       "metric":"Returned expected readable identities / eligible readable identities",
                       "coverage_prediction":"Missing source identities account for omissions",
                       "retrieval_prediction":"Readable expected identities fail retrieval",
                       "inconclusive_if":"Controls cannot identify the requested population",
                       "peer_response":{"target":"P1","stance":"challenge","reason":"Fixture response to peer measurement"} if round_two else None}}

def parse(doc,round_two=False):
    return parse_for_stage(contract(),STAGE,"planner",json.dumps(doc),REFS[:3 if round_two else 2])

def test_frozen_scope_and_alias_append_only(tmp_path):
    store=FileSystemArtifactStore(tmp_path/"objects")
    assert publish_frozen_inputs(BUNDLE,store)==BUNDLE["plan"]["ref"]
    original=json.loads((ROOT/"configs/research/anvil_diagnosis_planner_first_live_v1.json").read_bytes())
    assert [row["document"]["text"] for row in original["materials"]]==[row["document"]["text"] for row in BUNDLE["materials"]]
    assert original["plan"]["document"]["investigation"]!=BUNDLE["plan"]["document"]["investigation"]
    assert aliases(REFS[:2])=={key:value for key,value in aliases(REFS).items() if key!="E3"}
    prompt=contract().prompt(task())
    assert all(ref not in prompt for ref in REFS)
    assert "- E1: objective:" in prompt and "- E2: evidence:" in prompt and "E3" not in prompt
    assert "- action: request_recheck\n" in prompt
    assert "branch_new_experiment" not in prompt and "replace_or_mix_dataset" not in prompt
    assert "- E3: evidence:" in contract().prompt(task(True))
    assert parse(answer()).evidence_refs==(REFS[1],)
    assert parse(answer(True),True).evidence_refs==tuple(REFS[1:])

@pytest.mark.parametrize("labels",[["E3"],["E2","E2"],["E1"],["e2"],["P1"],[REFS[1]],[REFS[1][7:]],[]])
def test_aliases_never_guess_or_reference_unseen_material(labels):
    doc=answer()
    doc["evidence_refs"]=labels
    with pytest.raises(ValueError,match="observation aliases"):
        parse(doc)

def test_scope_and_peer_response_rules():
    doc=answer()
    doc["action"]="branch_new_experiment"
    with pytest.raises(ValueError,match="evaluation-only"):
        parse(doc)
    doc=answer()
    doc["decision"]="replace_or_mix_dataset"
    with pytest.raises(ValueError,match="evaluation-only"):
        parse(doc)
    doc=answer(True)
    doc["science"]["peer_response"]["target"]="P2"
    with pytest.raises(ValueError,match="actual other specialist"):
        parse(doc,True)
    doc=answer()
    doc["science"]["peer_response"]={"target":"P1","stance":"revise","reason":"impossible peer"}
    with pytest.raises(ValueError,match="round one"):
        parse(doc)
    doc=answer(True)
    doc["science"]["metric"]=""
    with pytest.raises(ValueError,match="measurement fields"):
        parse(doc,True)

def test_raw_receipt_replay_and_mapping_tamper(tmp_path):
    store=FileSystemArtifactStore(tmp_path/"objects")
    t=task()
    c=contract()
    raw=json.dumps(answer(),indent=2)
    prompt=c.prompt(t)
    receipt=dict(**receipt_fields(t),role=t.role,stage_name=t.stage_name,status="accepted",
        prompt=prompt,prompt_sha256=sha256(prompt.encode()).hexdigest(),
        raw_output=raw,output_sha256=sha256(raw.encode()).hexdigest(),
        evidence_refs=REFS[:2],answer=parse(answer()).to_dict())
    ref=publish(store,receipt)
    result=verify_inference_receipt(store,ref,c)
    assert result["raw_output"]==raw and result["answer"]["evidence_refs"]==[REFS[1]]
    forged=dict(receipt,evidence_aliases={"E1":REFS[1],"E2":REFS[0]})
    with pytest.raises(ValueError,match="alias mapping"):
        verify_inference_receipt(store,publish(store,forged),c)
    forged=dict(receipt,schema="role-inference.v1")
    with pytest.raises(ValueError,match="input/output mismatch"):
        verify_inference_receipt(store,publish(store,forged),c)
    forged=dict(receipt,answer=dict(receipt["answer"],evidence_refs=[REFS[0]]))
    with pytest.raises(ValueError,match="decision differs"):
        verify_inference_receipt(store,publish(store,forged),c)
    rejected=dict(receipt,status="rejected",error="fake rejection")
    rejected.pop("answer")
    with pytest.raises(ValueError,match="parses successfully"):
        verify_inference_receipt(store,publish(store,rejected),c)

def test_duplicate_json_keys_are_rejected():
    raw=json.dumps(answer()).replace('"confidence": 0.5','"confidence": 0.5, "confidence": 0.6')
    with pytest.raises(ValueError,match="duplicate"):
        parse_for_stage(contract(),STAGE,"planner",raw,REFS[:2])

def test_original_contract_still_rejects_bare_digests():
    doc=answer()
    del doc["science"]
    doc["evidence_refs"]=[REFS[1][7:]]
    with pytest.raises(ValueError,match="missing, duplicate or empty evidence"):
        contract().parse("planner",json.dumps(doc),set(REFS[:2]))
