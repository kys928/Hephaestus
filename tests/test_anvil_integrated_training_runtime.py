"""Actual small Phi-family optimizer step through the integrated runtime, not a GPU claim."""
import pytest
torch=pytest.importorskip("torch")
pytest.importorskip("transformers")
from contextlib import contextmanager
from types import SimpleNamespace
from pathlib import Path
from hephaestus.training.anvil_sequential import SequentialRuntime,TRAINING_RUNTIME,TRAINING_RUNTIME_REF
from hephaestus.llm.anvil_judge_fp32_candidate import PROFILE_REF,judge_fp32
from test_anvil_judge_fp32_candidate import fixture

def test_integrated_judge_short_trajectory_updates_and_preserves_profile(tmp_path,monkeypatch):
    from hephaestus.training import anvil_sequential as seq
    a,obs,s,row=fixture()
    calls=[]
    @contextmanager
    def profile(actor):
        calls.append("enter")
        with judge_fp32(actor):yield
        calls.append("exit")
    monkeypatch.setattr(seq,"judge_fp32",profile)
    a.sample=lambda *_args,**_kwargs:(calls.append(("rollout",a.autocast_bf16,a.likelihood_execution)) or s)
    a.cache_reference_rows=lambda rows:1
    # Isolate checkpoint serialization here; existing full suite checks actual
    # checkpoint save, restore and five-role frontier on tiny fixtures.
    def save(root,actor,optimizer,receipt,**kw):
        assert receipt["optimizer_updates"]==1 and receipt["changed_parameters"]>0
        assert actor.autocast_bf16 and actor.likelihood_execution=="matched_cached"
        return {"policy_ref":"sha256:"+"f"*64}
    monkeypatch.setattr(seq,"save_role_checkpoint",save)
    identity=a.identity
    runtime=SequentialRuntime(tmp_path,load_actor=lambda *_:a,execution_ref="fixture",
        training_runtime_ref=TRAINING_RUNTIME_REF,activation_checkpointing=True)
    assert runtime.sample(identity,obs,1,384)==s and s.tokens<64
    before={n:p.detach().clone() for n,p in a.model.named_parameters()}
    replay=SimpleNamespace(admits=lambda rows:rows==[row],manifest_ref="sha256:"+"d"*64)
    receipt,_=runtime.update(identity,[(SimpleNamespace(role="judge",observation=obs,sample=s),1.)],replay,[row],restore_optimizer=False)
    assert calls==["enter",("rollout",False,"full_sequence"),"exit","enter","exit"]
    assert receipt["judge_profile_ref"]==PROFILE_REF and receipt["training_runtime_ref"]==TRAINING_RUNTIME_REF
    assert receipt["optimizer_cpu_tensor_bytes"]>0 and any(not torch.equal(p,before[n]) for n,p in a.model.named_parameters())
    assert TRAINING_RUNTIME["minimum_natural_eos_tokens"] is None

def test_runtime_profile_binding_and_unknown_profile_rejected(tmp_path):
    a=SequentialRuntime(tmp_path,load_actor=None,execution_ref="fixture")
    b=SequentialRuntime(tmp_path,load_actor=None,execution_ref="fixture",training_runtime_ref=TRAINING_RUNTIME_REF)
    assert a.ref!=b.ref
    with pytest.raises(PermissionError):SequentialRuntime(tmp_path,load_actor=None,execution_ref="fixture",training_runtime_ref="bad")
    with pytest.raises(PermissionError):SequentialRuntime(tmp_path,load_actor=None,execution_ref="fixture",training_runtime_ref=TRAINING_RUNTIME_REF,activation_checkpointing=False)

def test_memory_floor():
    import sys,json
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
    from anvil_ctde_training_memory import memory_plan,admit_memory,GIB
    manifest=json.loads((Path(__file__).resolve().parents[1]/"configs/models/anvil_sequential_model_files.json").read_text())
    m=memory_plan(manifest)
    assert m["estimated_only"] and m["minimum_free_gpu_bytes"]<96*GIB
    assert m["roles"]["planner"]["estimated_gpu_weights_gradients_bytes"]==4*17836123192
    assert admit_memory(m,188*GIB,95*GIB)["admission_floor_passed"]
    with pytest.raises(RuntimeError):admit_memory(m,64*GIB,95*GIB)
    with pytest.raises(RuntimeError):admit_memory(m,188*GIB,48*GIB)


@pytest.mark.parametrize("first,second",[
    ("hephaestus.training.anvil_sequential","hephaestus.llm.anvil_judge_fp32_candidate"),
    ("hephaestus.llm.anvil_judge_fp32_candidate","hephaestus.training.anvil_sequential"),
])
def test_fresh_process_import_order(first,second):
    import subprocess,sys
    subprocess.run([sys.executable,"-c",f"import {first}; import {second}"],check=True,timeout=30)
