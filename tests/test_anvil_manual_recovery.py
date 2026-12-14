"""CPU-only recovery and real tiny optimizer tests; no paid diagnostics."""
import json
from dataclasses import replace
from pathlib import Path
import pytest
torch=pytest.importorskip("torch")
pytest.importorskip("numpy")
from hephaestus.schemas.anvil_ctde import ROLES,digest,PolicyIdentity
from hephaestus.state.anvil_manual_recovery import RecoveryRecords
from hephaestus.training.anvil_manual_campaign import ManualOpportunityCampaign
from hephaestus.training.anvil_manual_runtime import ManualSequentialRuntime
from hephaestus.research.anvil_role_opportunity import OPPORTUNITY_REF
from test_anvil_ctde_sequential import fixture,TinyPolicy,weight
from test_anvil_ctde import spec

def plan():
    return dict(schema="test",sku="cpu",campaign={"campaign_id":"fixture-five"},
        protocol_ref="test",registry_ref="test",model_manifest_ref="test",
        train_scenarios_ref="test",replay_refs={},retention={},protected_evaluation=False,
        production_promotion=False,opportunity_protocol_ref=OPPORTUNITY_REF,training_runtime_ref="test")

def manual(study,recovery,*,recover_only=False):
    return ManualOpportunityCampaign(study.plan,initial=study.initial,runtime=study.runtime,
        critic=study.critic,curriculum=study.curriculum,role_replay=study.role_replay,
        journal=study.journal,authorize=study.authorize,opportunity_protocol_ref=OPPORTUNITY_REF,recovery=recovery,recover_only=recover_only)

def test_recover_original_completed_trajectories_and_only_missing_branch(tmp_path):
    a=tmp_path/"original";a.mkdir()
    original=fixture(a,sequential=True,epochs=1,opportunity=True,
                     authorize=lambda ref,phase:phase!="critic_update")
    with pytest.raises(PermissionError):original.run([spec()])
    records=[original.journal.read(r["trajectory_ref"]) for r in original.journal.repository.all("anvil.ctde.trajectories")]
    remote=tmp_path/"archive";recovery=RecoveryRecords(remote,plan(),resume=False)
    branches=[d for d in records if d["schema"]=="anvil.ctde-counterfactual-branch.v1"]
    missing=branches[-1]
    # Remove that branch and its completed credit record to simulate interruption.
    missing_ref=digest(missing)
    for d in records:
        if digest(d)==missing_ref or (d["schema"]=="anvil.ctde-credit.v1" and any(
                a["branch_ref"]==missing_ref for row in d["alternatives"] for a in row["alternatives"])):continue
        recovery.retain(d)
    b=tmp_path/"resume";b.mkdir()
    resumed=fixture(b,sequential=True,epochs=1,opportunity=True)
    study=manual(resumed,RecoveryRecords(remote,plan(),resume=True))
    calls=[];sample=study.runtime.sample
    study.runtime.sample=lambda *args,**kwargs:(calls.append(args[0].role) or sample(*args,**kwargs))
    results=study.run([spec()])
    assert calls and len(calls)==len(missing["trajectory"]["transitions"])
    assert results[0]["actual_actor_optimizer_updates"]==5
    assert {digest(study.journal.read(r)) for r in results[0]["trajectory_refs"]}=={
        digest(d) for d in records if d["schema"]=="anvil.cooperative-trajectory.v1"}
    assert all(weight(b,results[0]["roles"][r]["policy_ref"]).item()!=-1. for r in ROLES)
    assert study.recovery.matching("anvil.ctde-counterfactual-branch.v1",lambda d:digest(d)==missing_ref)[1] is not None

@pytest.mark.parametrize("bounded_optimizer",[False,True])
def test_persisted_role_is_restored_not_reoptimized(tmp_path,monkeypatch,bounded_optimizer):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    from anvil_ctde_manual_persistence import ManualCheckpointStore
    if bounded_optimizer:
        from hephaestus.training import anvil_bounded_adamw
        monkeypatch.setattr(anvil_bounded_adamw,"host_memory",lambda:(94_000_000_000,80*1024**3))
        monkeypatch.setattr(anvil_bounded_adamw,"available_cores",lambda:16)
    remote=tmp_path/"records";recovery=RecoveryRecords(remote,plan(),resume=False)
    export=tmp_path/"export"
    a=tmp_path/"first";a.mkdir()
    b=tmp_path/"resume";b.mkdir()
    def build(root,recovery,authorize=None):
        old=fixture(root,sequential=True,epochs=1,opportunity=True,authorize=authorize)
        store=ManualCheckpointStore(root,export,64*1024**2)
        old.runtime=ManualSequentialRuntime(root/"weights",load_actor=old.runtime.load_actor,
            execution_ref=OPPORTUNITY_REF,adamw={"lr":.01},activation_checkpointing=False,
            verify_reload=True,role_memory={r:{"estimated_fp32_weights_bytes":4} for r in ROLES},
            recovery=recovery,retain_role=store.retain,restore_role=store.restore,bounded_optimizer=bounded_optimizer)
        return manual(old,recovery)
    first=build(a,recovery,lambda ref,phase:phase!="actor_update:diagnosis")
    with pytest.raises(PermissionError):first.run([spec()])
    saved=[d for d in recovery.documents.values() if d["schema"]=="anvil.manual-role-update.v1"]
    assert len(saved)==1 and saved[0]["receipt"]["role"]=="judge"
    resumed=build(b,RecoveryRecords(remote,plan(),resume=True))
    resumed.recover_only=True
    assert resumed.recovery.require_role_checkpoint("judge",saved[0]["checkpoint"]["policy_ref"])==saved[0]
    loaded=[];loader=resumed.runtime.load_actor
    resumed.runtime.load_actor=lambda identity,training:(loaded.append((identity.role,training)) or loader(identity,training))
    result=resumed.run([spec()])[0]
    assert not any(role=="judge" for role,_ in loaded)
    assert result["roles"]["judge"]["policy_ref"]==saved[0]["checkpoint"]["policy_ref"]
    assert result["actual_actor_optimizer_updates"]==5
    if bounded_optimizer:
        from hephaestus.training.anvil_bounded_adamw import BoundedCPUAdamW
        for role in ROLES:
            record=resumed.journal.read(result["roles"][role]["receipt_ref"])
            path=b/"weights"/("policy-"+result["roles"][role]["policy_ref"][7:])
            assert record["receipt"]["optimizer_storage"]=="sharded_local_fp32"
            assert record["receipt"]["changed_parameters"]>0
            assert BoundedCPUAdamW.verify_checkpoint(path)==record["checkpoint"]["tensor_fingerprints"]["optimizer"]
    assert len([d for d in resumed.recovery.documents.values() if d["schema"]=="anvil.manual-role-update.v1"])==5
    from anvil_ctde_sequential_export import export_population,verify_export
    receipt=export_population(root=b,journal=resumed.journal,frontier_ref=resumed.frontiers.frontiers()[-1]["frontier_ref"],
                              destination=export,maximum_bytes=64*1024**2,resume_existing=True)
    assert verify_export(export,receipt["population_export_ref"])["current"]=={r:result["roles"][r]["policy_ref"] for r in ROLES}

def test_recovery_rejects_changed_plan(tmp_path):
    source=tmp_path/"archive"
    RecoveryRecords(source,plan(),resume=False)
    p=plan();p["registry_ref"]="different"
    with pytest.raises(PermissionError):RecoveryRecords(source,p,resume=True)

def test_manual_launcher_scope_has_no_imposed_deadline_or_budget():
    from pathlib import Path
    script=(Path(__file__).resolve().parents[1]/"scripts/anvil_ctde_manual_train.py").read_text()
    assert 'if not (args.run and args.retain)' in script
    assert 'if deadline else None' in script
    assert '2400<seconds' not in script and 'Decimal("2.80")' not in script


def test_recover_only_never_generates_missing_completed_trace(tmp_path):
    root=tmp_path/"local";root.mkdir()
    recovery=RecoveryRecords(tmp_path/"archive",plan(),resume=False)
    study=manual(fixture(root,sequential=True,epochs=1,opportunity=True),recovery,recover_only=True)
    study.runtime.sample=lambda *a,**k:pytest.fail("recover-only run attempted generation")
    with pytest.raises(PermissionError,match="refusing regeneration"):
        study.run([spec()])

def test_persisted_role_binding_mismatch_never_reoptimizes(tmp_path):
    from types import SimpleNamespace
    from hephaestus.training.anvil_sequential import SequentialRuntime
    recovery=RecoveryRecords(tmp_path/"archive",plan(),resume=False)
    identity=PolicyIdentity("judge","sha256:"+"a"*64)
    recovery.retain({"schema":"anvil.manual-role-update.v1","update_ref":"old-binding",
                     "receipt":{"role":"judge","old_policy_ref":identity.checkpoint_ref}})
    runtime=ManualSequentialRuntime(tmp_path/"weights",load_actor=lambda *a:pytest.fail("unexpected Judge load"),
        execution_ref="test",role_memory={},recovery=recovery,retain_role=None,restore_role=None)
    from dataclasses import dataclass
    @dataclass
    class Record:
        value:int=1
    replay=SimpleNamespace(admits=lambda rows:True,manifest_ref="sha256:"+"b"*64)
    with pytest.raises(PermissionError,match="refusing to retrain"):
        runtime.update(identity,[(Record(),.1)],replay,[{"input_ids":[1]}],restore_optimizer=False)


def test_sealed_update_recovers_after_cold_verification_failure(tmp_path,monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    from anvil_ctde_manual_persistence import ManualCheckpointStore
    from hephaestus.training import anvil_bounded_adamw as bounded
    monkeypatch.setattr(bounded,"host_memory",lambda:(94_000_000_000,80*1024**3))
    monkeypatch.setattr(bounded,"available_cores",lambda:16)
    remote=tmp_path/"archive";export=tmp_path/"export"
    def build(root,resume):
        root.mkdir()
        old=fixture(root,sequential=True,epochs=1,opportunity=True)
        recovery=RecoveryRecords(remote,plan(),resume=resume)
        store=ManualCheckpointStore(root,export,64*1024**2)
        old.runtime=ManualSequentialRuntime(root/"weights",load_actor=old.runtime.load_actor,
            execution_ref=OPPORTUNITY_REF,adamw={"lr":.01},activation_checkpointing=False,
            verify_reload=True,role_memory={r:{"estimated_fp32_weights_bytes":4} for r in ROLES},
            recovery=recovery,retain_role=store.retain,restore_role=store.restore,bounded_optimizer=True)
        return manual(old,recovery,recover_only=resume)
    first=build(tmp_path/"first",False)
    verify=bounded.BoundedCPUAdamW.verify_checkpoint
    def fail(cls,path):raise RuntimeError("interrupted read-only verification")
    with monkeypatch.context() as m:
        m.setattr(bounded.BoundedCPUAdamW,"verify_checkpoint",classmethod(fail))
        with pytest.raises(RuntimeError,match="interrupted read-only"):
            first.run([spec()])
    pending=[d for d in first.recovery.documents.values() if d["schema"]=="anvil.manual-sealed-update.v1"]
    assert len(pending)==1 and pending[0]["receipt"]["role"]=="judge"
    ref=pending[0]["checkpoint"]["policy_ref"]
    assert (export/"weights"/("policy-"+ref[7:])/"manifest.json").is_file()
    assert not any(d["schema"]=="anvil.manual-role-update.v1" for d in first.recovery.documents.values())
    resumed=build(tmp_path/"second",True)
    loaded=[];loader=resumed.runtime.load_actor
    resumed.runtime.load_actor=lambda ident,training:(loaded.append((ident.role,training)) or loader(ident,training))
    result=resumed.run([spec()])[0]
    assert ("judge",False) in loaded and ("judge",True) not in loaded
    assert result["roles"]["judge"]["policy_ref"]==ref
    record=resumed.journal.read(result["roles"]["judge"]["receipt_ref"])
    assert record["checkpoint"]["tensor_fingerprints"]==pending[0]["expected"]
    assert record["checkpoint"]["pre_save_tensor_fingerprints_verified"] is True
    assert result["actual_actor_optimizer_updates"]==5
