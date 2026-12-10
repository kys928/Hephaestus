"""Actual small CPU optimizer equivalence and whole-population recovery.

The actions are scripted to isolate the execution change; no real specialist or
CUDA qualification is claimed by this fixture.
"""
import pytest

# Research dependencies are optional in core CI; check before importing Anvil.
pytest.importorskip("numpy")
torch=pytest.importorskip("torch")

from dataclasses import replace
from hephaestus.schemas.anvil_ctde import ROLES,PolicyIdentity
from hephaestus.research.anvil_curriculum import AdaptiveCurriculum,PartnerPopulation
from hephaestus.training.anvil_ctde import CentralCritic
from hephaestus.training.anvil_ctde_campaign import CTDECampaign,CTDEPlan
from hephaestus.training.anvil_ctde_sequential_campaign import SequentialCTDECampaign
from hephaestus.training.anvil_ctde_checkpoint import verify_checkpoint
from hephaestus.training.anvil_sequential import CPUAdamW,SequentialRuntime,checkpoint_layers
from hephaestus.state.anvil_ctde import CooperativeJournal
from hephaestus.storage.filesystem import FileSystemArtifactStore
from hephaestus.storage.sqlite import SQLiteStateRepository
from hephaestus.control.anvil_cooperative import CooperativeEpisode
from hephaestus.training.anvil_sandbox import NeuralSandbox
from test_anvil_ctde import ScriptedActor,spec

class TinyModel(torch.nn.Linear):
    def save_pretrained(self,path,safe_serialization=True):
        path.mkdir()
        torch.save(self.state_dict(),path/"weights.pt")

class TinyPolicy(ScriptedActor):
    def __init__(self,role):
        super().__init__(role)
        self.model=TinyModel(1,1,bias=False)
        self.device=torch.device("cpu")
        self.dirty=False
        with torch.no_grad():self.model.weight.fill_(-1.)
    def sample(self,obs,seed,max_tokens):
        assert not self.dirty
        sample=super().sample(obs,seed,max_tokens)
        return replace(sample,old_logprob=float(self.model.weight.detach().item()))
    def logprob(self,obs,sample):
        return self.model.weight.squeeze()
    def preservation_loss(self,rows):
        w=self.model.weight.squeeze()
        return (w+1)**2,(w+1)**2

class Replay:
    manifest_ref="sha256:"+"d"*64
    def sample(self,count,seed):
        return [{"input_ids":[1,2],"assistant_start":1}]*count
    def admits(self,rows):return bool(rows)

def fixture(root,*,sequential,authorize=None,epochs=2,opportunity=False,policy=TinyPolicy,report_opportunity=lambda **_:None):
    torch.manual_seed(271828)
    plan=CTDEPlan("fixture-five",epochs=epochs,episodes_per_role=1,alternatives=1,
                 replay_batch=1,turn_budget=16,critic_mix=.25,token_budget=256)
    critic=CentralCritic(len(CooperativeEpisode(NeuralSandbox(spec())).critic_features()))
    journal=CooperativeJournal(SQLiteStateRepository(root/"state.sqlite"),
                                FileSystemArtifactStore(root/"objects"))
    common=dict(critic=critic,curriculum=AdaptiveCurriculum(),
                role_replay={r:Replay() for r in ROLES},journal=journal,
                authorize=authorize or (lambda ref,phase:ref==plan.ref))
    def loader(identity,training):
        actor=policy(identity.role)
        if actor.identity!=identity:
            path=root/"weights"/("policy-"+identity.checkpoint_ref[7:])
            verify_checkpoint(path)
            actor.model.load_state_dict(torch.load(path/"model"/"weights.pt",weights_only=True),strict=True)
            actor.identity=identity
        actor.model.requires_grad_(training)
        return actor
    if sequential:
        runtime=SequentialRuntime(root/"weights",load_actor=loader,execution_ref=(__import__("hephaestus.research.anvil_role_opportunity",fromlist=["OPPORTUNITY_REF"]).OPPORTUNITY_REF if opportunity else "tiny-cpu"),
                                  adamw={"lr":.01},activation_checkpointing=False,verify_reload=True)
        options=dict(initial={r:policy(r).identity.checkpoint_ref for r in ROLES},runtime=runtime,**common)
        if opportunity:
            from hephaestus.training.anvil_ctde_opportunity_campaign import OpportunitySequentialCampaign
            from hephaestus.research.anvil_role_opportunity import OPPORTUNITY_REF
            return OpportunitySequentialCampaign(plan,**options,opportunity_protocol_ref=OPPORTUNITY_REF,
                report_opportunity=report_opportunity)
        return SequentialCTDECampaign(plan,**options)
    team={r:TinyPolicy(r) for r in ROLES}
    pop=PartnerPopulation(team,{r:[] for r in ROLES})
    return CTDECampaign(plan,population=pop,
        optimizers={r:torch.optim.AdamW(a.model.parameters(),lr=.01,foreach=False,fused=False) for r,a in team.items()},
        checkpoint_root=root/"weights",archive_loader=lambda role,checkpoint:loader(
            PolicyIdentity(role,checkpoint["policy_ref"]),False),**common)

def weight(root,ref):
    return torch.load(root/"weights"/("policy-"+ref[7:])/"model"/"weights.pt",weights_only=True)["weight"]

def assert_same_tree(a,b):
    if isinstance(a,torch.Tensor):torch.testing.assert_close(a,b,rtol=0,atol=0)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:assert_same_tree(a[key],b[key])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b,strict=True):assert_same_tree(x,y)
    else:assert a==b

def test_cpu_adamw_matches_native_and_next_update_after_restore():
    torch.manual_seed(5)
    native=torch.nn.Linear(7,3);off=torch.nn.Linear(7,3)
    off.load_state_dict(native.state_dict())
    a=torch.optim.AdamW(native.parameters(),lr=.005,foreach=False,fused=False)
    b=CPUAdamW(off,lr=.005)
    for i in range(3):
        x=torch.arange(21,dtype=torch.float32).reshape(3,7)/21+i
        for model,opt in ((native,a),(off,b)):
            opt.zero_grad()
            model(x).square().mean().backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
        assert_same_tree(native.state_dict(),off.state_dict())
        assert_same_tree(a.state_dict(),b.state_dict()["optimizer"])
        assert all(m.numel()==0 for m in b.masters)
        if i==1:
            resumed=torch.nn.Linear(7,3)
            resumed.load_state_dict(off.state_dict())
            c=CPUAdamW(resumed,lr=.005)
            c.load_state_dict(b.state_dict())
            off,b=resumed,c

def test_layer_checkpoint_preserves_eval_forward_and_gradients():
    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model=torch.nn.Module()
            self.model.layers=torch.nn.ModuleList([torch.nn.Sequential(torch.nn.Linear(4,4),
                    torch.nn.Dropout(.4),torch.nn.Tanh()) for _ in range(3)])
        def forward(self,x):
            for layer in self.model.layers:x=layer(x)
            return x
    torch.manual_seed(9);a=Net().eval();b=Net().eval()
    b.load_state_dict(a.state_dict())
    assert checkpoint_layers(b)==3
    x=torch.arange(8,dtype=torch.float32).reshape(2,4)
    for net in (a,b):net(x).square().mean().backward()
    torch.testing.assert_close(a(x),b(x),rtol=0,atol=0)
    for p,q in zip(a.parameters(),b.parameters(),strict=True):
        torch.testing.assert_close(p.grad,q.grad,rtol=0,atol=0)
    assert not any(m.training for m in b.modules())

def test_two_rounds_sequential_match_resident(tmp_path):
    a=tmp_path/"resident";a.mkdir()
    b=tmp_path/"sequential";b.mkdir()
    resident=fixture(a,sequential=False);r=resident.run([spec()])
    sequential=fixture(b,sequential=True);s=sequential.run([spec()])
    assert len(r)==len(s)==2
    for old,new in zip(r,s,strict=True):
        assert old["mean_train_reward"]==new["mean_train_reward"]
        assert old["critic_loss"]==new["critic_loss"]
        assert new["actual_actor_optimizer_updates"]==5
        for role in ROLES:
            record=sequential.journal.read(new["roles"][role]["receipt_ref"])
            assert record["checkpoint"]["cold_reload_verified"] is True
        for role in ROLES:
            torch.testing.assert_close(weight(a,old["roles"][role]["policy_ref"]),
                weight(b,new["roles"][role]["policy_ref"]),rtol=0,atol=0)
    assert_same_tree(resident.critic.model.state_dict(),sequential.critic.model.state_dict())
    assert_same_tree(resident.critic.optimizer.state_dict(),sequential.critic.optimizer.state_dict())

def test_interrupted_round_recovers_from_whole_population(tmp_path):
    a=tmp_path/"clean";a.mkdir()
    b=tmp_path/"interrupted";b.mkdir()
    clean=fixture(a,sequential=True)
    expected=clean.run([spec()])
    def authorize(ref,phase):return phase!="actor_update:planner"
    interrupted=fixture(b,sequential=True,authorize=authorize)
    with pytest.raises(PermissionError):interrupted.run([spec()])
    assert len(interrupted.frontiers.frontiers())==1
    assert len(list((b/"weights").glob("policy-*")))==2
    resumed=fixture(b,sequential=True)
    actual=resumed.run([spec()])
    assert len(resumed.frontiers.frontiers())==3
    for old,new in zip(expected,actual,strict=True):
        assert old["mean_train_reward"]==new["mean_train_reward"]
        assert old["critic_loss"]==new["critic_loss"]
        for role in ROLES:
            torch.testing.assert_close(weight(a,old["roles"][role]["policy_ref"]),
                weight(b,new["roles"][role]["policy_ref"]),rtol=0,atol=0)
    assert_same_tree(clean.critic.model.state_dict(),resumed.critic.model.state_dict())
    assert_same_tree(clean.critic.optimizer.state_dict(),resumed.critic.optimizer.state_dict())
    # Completed resume is read-only with respect to the population frontier.
    assert fixture(b,sequential=True).run([spec()])==actual

def test_one_round_export_and_cold_restore(tmp_path,monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    from anvil_ctde_sequential_export import export_population,restore_population
    source=tmp_path/"source";source.mkdir()
    study=fixture(source,sequential=True,epochs=1)
    original=study.run([spec()])
    frontier_ref=study.frontiers.frontiers()[-1]["frontier_ref"]
    remote=tmp_path/"remote"
    result=export_population(root=source,journal=study.journal,frontier_ref=frontier_ref,
                              destination=remote,maximum_bytes=64*1024**2)
    assert result["readback_verified"]
    restored=tmp_path/"restored"
    receipt=restore_population(remote,result["population_export_ref"],restored)
    assert receipt["all_five_roles_verified"]
    resumed=fixture(restored,sequential=True,epochs=1)
    assert resumed.run([spec()])==original
    assert_same_tree(study.critic.model.state_dict(),resumed.critic.model.state_dict())
    for role in ROLES:
        ref=original[0]["roles"][role]["policy_ref"]
        assert_same_tree(weight(source,ref),weight(restored,ref))


def test_opportunity_sequential_five_real_updates_export_restore(tmp_path,monkeypatch):
    from pathlib import Path
    from test_anvil_role_opportunity import StarvingActor
    from hephaestus.research.anvil_role_opportunity import OPPORTUNITY_REF
    from hephaestus.schemas.anvil_ctde import digest
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    from anvil_ctde_sequential_export import export_population,restore_population
    from anvil_ctde_sequential_evidence import evidence
    from anvil_live_pod_gateway import validate_telemetry
    class StarvingTiny(TinyPolicy):
        def sample(self,obs,seed,max_tokens):
            sampled=StarvingActor(self.identity.role).sample(obs,seed,max_tokens)
            return replace(sampled,policy_ref=self.identity.checkpoint_ref,
                old_logprob=float(self.model.weight.detach().item()))
        def preservation_loss(self,rows):
            w=self.model.weight.squeeze()
            return (w+.75)**2,(w+1)**2
    source=tmp_path/"source";source.mkdir()
    natural=tmp_path/"natural";natural.mkdir()
    control=fixture(natural,sequential=True,epochs=1,policy=StarvingTiny)
    with pytest.raises(RuntimeError,match="lacked one or more"):
        control.run([spec()])
    assert len(control.frontiers.frontiers())==1
    assert not list((natural/"weights").glob("policy-*"))
    events=[]
    study=fixture(source,sequential=True,epochs=1,opportunity=True,policy=StarvingTiny,
                  report_opportunity=lambda **row:events.append(validate_telemetry(dict(row,kind="opportunity",rank=0,ts_ms=1))))
    results=study.run([spec()]);result=results[0]
    assert result["actual_actor_optimizer_updates"]==5
    assert len(events)==10 and {e["anchor"] for e in events if e["phase"]=="credit"}==set(ROLES)
    assert all(e["credit"]>0 for e in events if e["phase"]=="credit")
    compact=evidence(study,results,maximum_bytes=1500000)
    assert compact["document"]["opportunity_protocol_ref"]==OPPORTUNITY_REF
    assert digest(compact["document"])==compact["sha256"]
    for role in ROLES:
        rr=study.journal.read(result["roles"][role]["receipt_ref"])
        assert rr["checkpoint"]["cold_reload_verified"] and rr["receipt"]["changed_parameters"]>0
        assert weight(source,result["roles"][role]["policy_ref"]).item()!=-1.
    for ref in result["credit_refs"]:
        record=study.journal.read(ref)
        assert record["opportunity_protocol_ref"]==OPPORTUNITY_REF
        assert record["scripted_prefix"]["scripted_actor_credit"] is False
        assert record["alternatives"]
    remote=tmp_path/"remote"
    exported=export_population(root=source,journal=study.journal,
        frontier_ref=study.frontiers.frontiers()[-1]["frontier_ref"],
        destination=remote,maximum_bytes=64*1024**2)
    assert exported["readback_verified"]
    restored=tmp_path/"restored"
    receipt=restore_population(remote,exported["population_export_ref"],restored)
    assert receipt["all_five_roles_verified"]
    resumed=fixture(restored,sequential=True,epochs=1,opportunity=True,policy=StarvingTiny)
    assert resumed.run([spec()])==results
    for role in ROLES:
        ref=result["roles"][role]["policy_ref"]
        assert_same_tree(weight(source,ref),weight(restored,ref))
        path="policy-"+ref[7:]
        assert_same_tree(torch.load(source/"weights"/path/"optimizer.pt",weights_only=True),
                         torch.load(restored/"weights"/path/"optimizer.pt",weights_only=True))
