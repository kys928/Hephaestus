import json
from pathlib import Path
from dataclasses import replace
import pytest
np=pytest.importorskip("numpy")
from hephaestus.schemas.anvil_ctde import ROLES,Scenario,digest
from hephaestus.evaluation.anvil_ctde_protected import private_material,seal_material,verify_seal,paired_scorecard,read_protocol
from hephaestus.training.anvil_sandbox import make_lab,CausalAttentionSandbox,NeuralSandbox
from hephaestus.control.anvil_cooperative import CooperativeEpisode

ROOT=Path(__file__).resolve().parents[1]
def protocol():
    return read_protocol(ROOT/"configs/research/anvil_ctde_acceptance.json")

def test_private_holdout_material_commitment_no_training_overlap():
    p=protocol()
    a=private_material(p,b"a"*32);b=private_material(p,b"b"*32)
    assert len(a["cases"])==540
    assert {r["case_ref"] for r in a["cases"]}.isdisjoint(r["case_ref"] for r in b["cases"])
    assert all(r["scenario"]["split"].startswith("protected_") for r in a["cases"])
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    key=Ed25519PrivateKey.generate()
    seal=seal_material(a,p,key)
    assert verify_seal(seal,p,key.public_key().public_bytes_raw().hex())["material_ref"]==digest(a)
    assert "cases" not in json.dumps(seal) and '"seed":' not in json.dumps(seal)
    with pytest.raises(PermissionError):verify_seal(seal,dict(p,primary={}),key.public_key().public_bytes_raw().hex())

def test_actual_transfer_attention_target_and_restore():
    torch=pytest.importorskip("torch");torch.set_num_threads(1)
    spec=Scenario("quadratic",153,("tokenizer_mismatch","undertraining"),"controlled","protected_transfer",.3,.8,8,32,8)
    lab=make_lab(spec)
    assert isinstance(lab,CausalAttentionSandbox)
    assert lab.steps==8
    assert lab.observe("tokenizer_audit")["roundtrip_sample_agreement"]==0
    before=lab.state_ref()
    restored=NeuralSandbox.restore(lab.state())
    assert isinstance(restored,CausalAttentionSandbox) and restored.state_ref()==before
    control=lab.clone().intervene("matched_continue")
    repair=restored.intervene("align_tokenizer")
    assert control["optimizer_updates"]==repair["optimizer_updates"]==48
    assert lab.state_ref()==before and restored.observe("tokenizer_audit")["roundtrip_sample_agreement"]==1
    assert CooperativeEpisode.restore(CooperativeEpisode(lab).state()).lab.state_ref()==before

def test_missing_pairs_cannot_pass():
    assert paired_scorecard(protocol(),[],{})["status"]=="inconclusive"
