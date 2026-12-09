"""CPU-only prospective curriculum qualification; scripted models are test doubles."""
import pytest
pytest.importorskip("numpy")
from hephaestus.schemas.anvil_ctde import Scenario,ROLES,PolicyIdentity,digest
from hephaestus.control.anvil_cooperative import CooperativeEpisode
from hephaestus.training.anvil_sandbox import NeuralSandbox
from hephaestus.training.anvil_ctde import rollout,verify_rollout,counterfactual_advantages
from hephaestus.llm.anvil_ctde_actor import PolicySample,schema_for
from hephaestus.research.anvil_role_opportunity import prepare_opportunity,collect_opportunity,PREFIXES

def scenario(faults=("tokenizer_mismatch",),split="train",mode="controlled"):
    return Scenario("sum" if split=="train" else "product",123,tuple(sorted(faults)),
        mode,split,.3,.75,12,48,12)

class StarvingActor:
    """A legal test double that makes natural entry stop before any partner."""
    def __init__(self,role):
        self.identity=PolicyIdentity(role,"sha256:"+"a"*64)
        self.calls=0
    def sample(self,obs,seed,max_tokens):
        self.calls+=1
        opts=obs["allowed_options"]
        option=next((x for x in ("stop_unresolved","reject_plan","report_inconclusive","pass")
                     if x in opts),opts[0])
        return PolicySample({"option":option,"rationale":"Explicit CPU test double.",
            "evidence_refs":[],"prediction":"inconclusive"},(1,),(2,),-1.,
            self.identity.checkpoint_ref,digest(schema_for(obs)),"eos")

def test_natural_rollout_starves_controller_and_other_roles():
    team={r:StarvingActor(r) for r in ROLES}
    trace=rollout(CooperativeEpisode(NeuralSandbox(scenario())),team,271828)
    assert verify_rollout(trace)
    assert [t.role for t in trace.transitions]==["judge"]
    assert counterfactual_advantages(trace,team,samples=1,anchor="controller")==[]
    assert team["controller"].calls==0

@pytest.mark.parametrize("role",ROLES)
@pytest.mark.parametrize("mode",("controlled","adversarial","open_ended"))
def test_prefix_legal_reproducible_without_hidden_label_selection(role,mode):
    a,receipt=prepare_opportunity(scenario(mode=mode),role)
    b,other=prepare_opportunity(scenario(mode=mode),role)
    assert a.active_role==role and not a.terminal
    assert receipt==other and a.state_ref()==b.state_ref()
    assert receipt["prefix_state_ref"]==a.state_ref()
    assert CooperativeEpisode.restore(a.state()).state_ref()==a.state_ref()
    assert receipt["scripted_actor_credit"] is False and receipt["scripted_model_tokens"]==0
    assert len(receipt["scripted_actions"])==len(PREFIXES[role])
    assert receipt["reserved_budget_units"]==len(PREFIXES[role])
    assert a.tokens_used==len(PREFIXES[role])
    assert a.lab.experiments==int(role=="evaluator")
    if role=="controller":
        assert a.phase=="approval" and set(a.allowed())=={"execute","reject_plan"}
    if role=="evaluator":
        assert a.phase=="evaluation" and len(a.interventions)==1
        assert a.interventions[0]["intervention"]=="matched_continue"
    _,different=prepare_opportunity(scenario((),mode=mode),role)
    assert different["scripted_actions"]==receipt["scripted_actions"]

@pytest.mark.parametrize("role",ROLES)
def test_real_decision_opportunity_even_for_starving_team(role):
    team={r:StarvingActor(r) for r in ROLES}; branches=[]
    trace,credits,receipt=collect_opportunity(scenario(),role,team,271828,
        turn_budget=12,token_budget=128,alternatives=1,
        retain_branch=lambda doc:branches.append(doc) or digest(doc))
    assert trace.transitions[0].role==role and team[role].calls>=2
    assert all(c["role"]==role for c in credits)
    assert len(branches)==len(credits)>0
    assert all(c["transition"]>=0 for c in credits)
    assert verify_rollout(trace)
    assert digest(trace.transitions[0].prefix)==receipt["prefix_state_ref"]
    assert trace.score["output_tokens"]==sum(t.sample.tokens for t in trace.transitions)
    assert trace.score["tokens_used"]==trace.score["output_tokens"]+receipt["reserved_budget_units"]
    assert all(t.sample.policy_ref==team[t.role].identity.checkpoint_ref for t in trace.transitions)
    if role=="controller":
        assert trace.transitions[0].sample.action["option"]=="reject_plan"
    if role=="evaluator":
        assert trace.transitions[0].sample.action["option"]=="report_inconclusive"

def test_no_protected_or_exhausted_opportunity():
    with pytest.raises(PermissionError):prepare_opportunity(scenario(split="development"),"judge")
    with pytest.raises(ValueError):prepare_opportunity(scenario(),"evaluator",turn_budget=4)
    with pytest.raises(ValueError):prepare_opportunity(scenario(),"controller",experiment_budget=0)
