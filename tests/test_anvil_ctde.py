"""Real isolated neural experiments, dynamic episodes and actual small policy updates."""
import json
from dataclasses import replace
from pathlib import Path
import pytest
np=pytest.importorskip("numpy")
from hephaestus.schemas.anvil_ctde import Scenario,ROLES,FAULTS,PolicyIdentity,digest
from hephaestus.research.anvil_scenarios import generate,materialize,summarize
from hephaestus.training.anvil_sandbox import NeuralSandbox,INTERVENTION_STEPS
from hephaestus.control.anvil_cooperative import CooperativeEpisode
from hephaestus.training.anvil_ctde import rollout,counterfactual_advantages,CentralCritic,optimize_role,compare_teams
from hephaestus.llm.anvil_ctde_actor import PolicySample,schema_for
from hephaestus.research.anvil_curriculum import AdaptiveCurriculum,PartnerPopulation

def spec(faults=("tokenizer_mismatch",),mode="controlled",split="train"):
    return Scenario("sum" if split=="train" else "product",123,tuple(sorted(faults)),mode,split,.3,.75,3,16,12)

def act(ep,option):
    assert option in ep.allowed(), (ep.active_role,ep.phase,option,ep.allowed())
    ep.step({"option":option,"rationale":"Bounded test contribution."},token_count=12)

def test_corpus_families_modes_and_hidden_truth():
    specs=list(generate())
    assert len(specs)==720
    assert len({s.identity for s in specs})==720
    assert len({s.seed for s in specs})==720
    assert {s.family for s in specs if s.split=="train"}.isdisjoint({s.family for s in specs if s.split=="development"})
    assert {len(s.faults) for s in specs}=={0,1,2,3}
    row=materialize(spec())
    assert set(row["actor_start"])=={"objective","public","private"}
    text=json.dumps(row["actor_start"])
    for forbidden in ('"faults"','"seed"','"independent_nll"','"scenario_id"','"critic"'):
        assert forbidden not in text
    assert row["critic"]["references"][0]["actual_updates"]==INTERVENTION_STEPS

def test_real_sandbox_counterfactual_matched_dose_and_restore():
    lab=NeuralSandbox(spec(("tokenizer_mismatch","checkpoint_stale")))
    before=lab.state_ref()
    restored=NeuralSandbox.restore(lab.state())
    assert restored.state_ref()==before
    control=lab.clone().intervene("matched_continue")
    changed=restored.intervene("align_tokenizer")
    assert control["before_ref"]==changed["before_ref"]==before
    assert changed["optimizer_updates"]==control["optimizer_updates"]==INTERVENTION_STEPS
    assert changed["after"]["steps"]==control["after"]["steps"]
    assert lab.state_ref()==before
    assert "tokenizer_mismatch" not in restored.faults
    assert restored.observe("tokenizer_audit")["roundtrip_sample_agreement"]==1
    assert lab.observe("tokenizer_audit")["roundtrip_sample_agreement"]==0
    assert not np.array_equal(restored.weights[0],lab.weights[0])
    again=lab.clone().intervene("align_tokenizer")
    assert again==changed

def test_private_evidence_dynamic_request_and_exact_branch():
    ep=CooperativeEpisode(NeuralSandbox(spec()))
    act(ep,"begin")
    assert ep.active_role=="diagnosis"
    ob=ep.observation()
    assert "tokenizer_audit" not in ob["visible_evidence"]
    assert "optimizer_trace" in ob["visible_evidence"]
    act(ep,"request:tokenizer_audit")
    assert ep.active_role=="controller"
    snapshot=ep.state()
    branch=CooperativeEpisode.restore(snapshot)
    act(branch,"share:tokenizer_audit")
    assert branch.active_role=="diagnosis"
    assert "tokenizer_audit" in branch.observation()["visible_evidence"]
    assert "tokenizer_audit" not in ep.public_evidence
    assert ep.state_ref()==digest(snapshot)
    assert "critic" not in branch.observation()

def test_real_intervention_and_independent_reward():
    ep=CooperativeEpisode(NeuralSandbox(spec()))
    act(ep,"begin");act(ep,"hypothesis:tokenizer_mismatch")
    act(ep,"propose:align_tokenizer")
    assert ep.active_role=="controller" and ep.phase=="approval"
    act(ep,"execute")
    assert ep.active_role=="evaluator"
    assert ep.lab.experiments==1 and ep.lab.steps==32
    assert "independent_nll" not in json.dumps(ep.observation())
    act(ep,"report_improved")
    assert ep.active_role=="judge"
    act(ep,"declare:tokenizer_mismatch")
    while ep.active_role!="judge":act(ep,"pass")
    act(ep,"finish")
    score=ep.reward()
    assert score["diagnosis_f1"]==1 and score["resolved_fraction"]==1
    assert score["experiments"]==1 and score["invalid_actions"]==0
    assert ep.stage_records[-1]["phases"][-1]=="judge_exit"
    assert ep.terminal
    assert CooperativeEpisode.restore(ep.state()).reward()==score

def test_invalid_action_and_hard_budgets():
    ep=CooperativeEpisode(NeuralSandbox(spec()),turn_budget=2)
    act(ep,"begin")
    ep.step({"option":"execute","rationale":"Not permitted."},token_count=1)
    assert ep.terminal and ep.invalid_actions==1 and ep.lab.experiments==0
    ep=CooperativeEpisode(NeuralSandbox(spec()),token_budget=12)
    act(ep,"begin")
    assert ep.terminal and ep.reason=="token_limit"
    assert ep.tokens_used==12

class ScriptedActor:
    """Explicit test double for orchestration, not a specialist inference."""
    def __init__(self,role,key="a"):
        self.identity=PolicyIdentity(role,"sha256:"+key*64)
    def sample(self,obs,seed,max_tokens):
        opts=obs["allowed_options"]
        if "begin" in opts:option="begin"
        elif "execute" in opts:option="execute"
        elif "report_inconclusive" in opts:option="report_inconclusive"
        elif "finish" in opts:option="finish"
        elif "propose:align_tokenizer" in opts:option="propose:align_tokenizer" if seed%2 else "pass"
        else:option=opts[0]
        return PolicySample({"option":option,"rationale":"Scripted test only."},(1,),(2,),-1.,self.identity.checkpoint_ref,digest(schema_for(obs)),"eos")

def test_counterfactual_population_and_family_disjoint_eval(tmp_path):
    team={r:ScriptedActor(r) for r in ROLES}
    archive={r:[ScriptedActor(r,"b")] for r in ROLES}
    pop=PartnerPopulation(team,archive)
    selected=pop.team(anchor="planner",archive_probability=1.)
    assert selected["planner"] is team["planner"]
    assert all(selected[r] is archive[r][0] for r in ROLES if r!="planner")
    ep=CooperativeEpisode(NeuralSandbox(spec()),turn_budget=12)
    trace=rollout(ep,team,127)
    credit=counterfactual_advantages(trace,team,samples=2,max_branches=32,anchor="planner")
    assert credit and all(len(c["alternatives"])==2 for c in credit)
    assert all(c["role"]=="planner" for c in credit)
    assert ep.terminal
    comp=compare_teams([spec(split="development")],team,team,episode_budgets={"turn_budget":12})
    assert comp["mean_reward_delta"]==0 and comp["ties"]==1
    with pytest.raises(PermissionError):compare_teams([spec()],team,team)
    from hephaestus.state.anvil_ctde import CooperativeJournal
    from hephaestus.storage.filesystem import FileSystemArtifactStore
    from hephaestus.storage.sqlite import SQLiteStateRepository
    journal=CooperativeJournal(SQLiteStateRepository(tmp_path/"state.sqlite"),
                               FileSystemArtifactStore(tmp_path/"objects"))
    ref=journal.retain("cpu-fixture",trace.document())
    assert journal.read(ref)["score"]==trace.score

def test_adaptive_curriculum_does_not_consume_development():
    c=AdaptiveCurriculum()
    specs=list(generate())
    assert c.choose(specs).split=="train"
    with pytest.raises(PermissionError):c.record(spec(split="development"),.5)

def test_actual_torch_critic_and_role_policy_update():
    torch=pytest.importorskip("torch")
    team={r:ScriptedActor(r) for r in ROLES}
    trace=rollout(CooperativeEpisode(NeuralSandbox(spec()),turn_budget=12),team,77)
    critic=CentralCritic(len(trace.transitions[0].global_features))
    before=[p.detach().clone() for p in critic.model.parameters()]
    assert np.isfinite(critic.fit([trace]))
    assert any(not torch.equal(p,q) for p,q in zip(before,critic.model.parameters()))
    # Tiny differentiable policy exercises the actual CTDE optimizer, not a
    # claim of qualified HF token likelihood or a real specialist update.
    t=next(t for t in trace.transitions if t.role=="planner")
    class Actor:
        identity=team["planner"].identity
        def __init__(self):
            self.model=torch.nn.Linear(1,1,bias=False)
            with torch.no_grad():self.model.weight.fill_(-1.)
        def logprob(self,obs,sample):
            return self.model.weight.squeeze()
        def preservation_loss(self,rows):
            w=self.model.weight.squeeze()
            return (w+1)**2,(w+1)**2
    actor=Actor()
    optim=torch.optim.SGD(actor.model.parameters(),lr=.01)
    before=actor.model.weight.detach().clone()
    result=optimize_role(actor,optim,[(t,1.)],[{"input_ids":[1,2],"assistant_start":1}],
                         replay_admission=lambda _:True)
    assert result["optimizer_updates"]==1 and actor.model.weight.item()>before.item()
    assert result["promotion_authorized"] is False
