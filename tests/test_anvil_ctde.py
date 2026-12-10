"""Real isolated neural experiments, dynamic episodes and actual small policy updates."""
import json
from dataclasses import replace
from pathlib import Path
import pytest
np=pytest.importorskip("numpy")
from hephaestus.schemas.anvil_ctde import Scenario,ROLES,FAULTS,PolicyIdentity,digest
from hephaestus.research.anvil_scenarios import generate,materialize,summarize
from hephaestus.training.anvil_sandbox import NeuralSandbox,INTERVENTION_STEPS,INITIAL_STEPS
from hephaestus.control.anvil_cooperative import CooperativeEpisode
from hephaestus.training.anvil_ctde import rollout,counterfactual_advantages,CentralCritic,optimize_role,compare_teams
from hephaestus.llm.anvil_ctde_actor import PolicySample,schema_for
from hephaestus.research.anvil_curriculum import AdaptiveCurriculum,PartnerPopulation

def spec(faults=("tokenizer_mismatch",),mode="controlled",split="train"):
    return Scenario("sum" if split=="train" else "product",123,tuple(sorted(faults)),mode,split,.3,.75,12,48,12)

def act(ep,option):
    assert option in ep.allowed(), (ep.active_role,ep.phase,option,ep.allowed())
    ep.step({"option":option,"rationale":"Bounded test contribution.","evidence_refs":[],
             "prediction":"lower" if option.startswith("propose:") else "inconclusive"},token_count=12)

def test_corpus_families_modes_and_hidden_truth():
    specs=list(generate())
    assert len(specs)==1212
    assert len({s.identity for s in specs})==1212
    assert len({s.seed for s in specs})==1212
    assert {s.family for s in specs if s.split=="train"}.isdisjoint({s.family for s in specs if s.split=="development"})
    assert {len(s.faults) for s in specs}=={0,1,2,3}
    assert sum(not s.faults for s in specs if s.split=="train")==144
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
    assert ep.lab.experiments==1 and ep.lab.steps==INITIAL_STEPS+INTERVENTION_STEPS
    assert "independent_nll" not in json.dumps(ep.observation())
    act(ep,"report_improved")
    assert ep.active_role=="judge"
    act(ep,"record_result")
    act(ep,"begin")
    while ep.active_role!="judge":act(ep,"pass")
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
    ep.step({"option":"execute","rationale":"Not permitted.","evidence_refs":[],"prediction":"inconclusive"},token_count=1)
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
        return PolicySample({"option":option,"rationale":"Scripted test only.","evidence_refs":[],
                             "prediction":"inconclusive"},(1,),(2,),-1.,self.identity.checkpoint_ref,digest(schema_for(obs)),"eos")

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

def test_actual_hf_masked_likelihood_and_update():
    """Random tiny GPT2, real byte-level HF tokenizer and grammar, actual gradients."""
    torch=pytest.importorskip("torch")
    pytest.importorskip("xgrammar")
    transformers=pytest.importorskip("transformers")
    from copy import deepcopy
    from tokenizers import Tokenizer,models,pre_tokenizers,decoders,trainers
    from hephaestus.llm.anvil_ctde_actor import HFCooperativeActor
    tokenizer=Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder=decoders.ByteLevel()
    tokenizer.train_from_iterator(["Return exactly one JSON object. Evidence and reasoning.",
        '{"option":"pass","rationale":"test"}'],
        trainers.BpeTrainer(vocab_size=300,initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                            special_tokens=["[UNK]","[PAD]","[BOS]","[EOS]"]))
    tok=transformers.PreTrainedTokenizerFast(tokenizer_object=tokenizer,
        unk_token="[UNK]",pad_token="[PAD]",bos_token="[BOS]",eos_token="[EOS]",
        chat_template="{% for message in messages %}{{ message['role'] }}:{{ message['content'] }}{% endfor %}")
    torch.manual_seed(7)
    model=transformers.GPT2LMHeadModel(transformers.GPT2Config(vocab_size=len(tok),n_embd=16,n_layer=1,n_head=2,
        n_positions=1024,bos_token_id=tok.bos_token_id,eos_token_id=tok.eos_token_id,pad_token_id=tok.pad_token_id))
    teacher=deepcopy(model).requires_grad_(False)
    actor=HFCooperativeActor(model,tok,PolicyIdentity("planner","sha256:"+"c"*64),reference=teacher)
    obs={"role":"planner","allowed_options":["pass","propose:align_tokenizer"],"visible_evidence":{}}
    sample=actor.sample(obs,17,max_tokens=48)
    assert sample.tokens>0
    lp=actor.logprob(obs,sample)
    assert abs(float(lp.detach())-sample.old_logprob)<.02
    from hephaestus.training.anvil_ctde import Transition
    transition=Transition({},obs,"planner",sample,[0.])
    replay=[{"input_ids":[tok.bos_token_id,10,11,tok.eos_token_id],"assistant_start":2}]
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4)
    before=model.get_input_embeddings().weight.detach().clone()
    result=optimize_role(actor,optimizer,[(transition,.5)],replay,replay_admission=lambda _:True)
    assert result["optimizer_updates"]==1
    assert not torch.equal(before,model.get_input_embeddings().weight)
    assert all(p.grad is None for p in teacher.parameters())

def test_original_role_replay_source_and_counts():
    from hephaestus.training.anvil_role_replay import original_train_cases
    import subprocess
    root=Path(__file__).resolve().parents[1]
    result=subprocess.run(["git","cat-file","-e","c831bbfc0e2054d54fccd1ef374fd84722612c79^{commit}"],cwd=root,capture_output=True)
    if result.returncode:pytest.skip("shallow checkout lacks frozen training source")
    for role,count in zip(("controller","diagnosis","planner","evaluator","judge"),(1200,1800,1500,1500,1200)):
        rows=original_train_cases(root,role)
        assert len(rows)==count
        assert all(c["split"]=="train" and c["role"]==role for c,_ in rows)

def test_cold_trajectory_replay_detects_tampering():
    from hephaestus.training.anvil_ctde import verify_rollout
    team={r:ScriptedActor(r) for r in ROLES}
    trace=rollout(CooperativeEpisode(NeuralSandbox(spec()),turn_budget=10),team,15)
    assert verify_rollout(trace)
    trace.score["reward"]+=.01
    with pytest.raises(ValueError,match="score differs"):verify_rollout(trace)

def test_integrity_repair_has_zero_weight_updates_and_prediction_contract():
    ep=CooperativeEpisode(NeuralSandbox(spec(("evaluation_leakage",))))
    initial=ep.lab.steps
    act(ep,"begin");act(ep,"pass");act(ep,"propose:independent_eval");act(ep,"execute")
    assert ep.lab.steps==initial
    assert ep.interventions[-1]["optimizer_updates"]==0
    assert ep.interventions[-1]["observed_direction"]=="unchanged"
    assert ep.lab.observe("evaluation_audit")["row_identity_overlap"]==0
    # Actor cannot cite evidence it hasn't observed.
    ep2=CooperativeEpisode(NeuralSandbox(spec()))
    act(ep2,"begin")
    ep2.step({"option":"pass","rationale":"Invalid citation.","evidence_refs":["tokenizer_audit"],
              "prediction":"inconclusive"},token_count=10)
    assert ep2.terminal and ep2.invalid_actions==1

def test_full_five_role_cooperative_optimizer_campaign(tmp_path):
    """Five genuine tiny differentiable policy parameters, no specialist weights."""
    torch=pytest.importorskip("torch")
    from hephaestus.training.anvil_ctde_campaign import CTDECampaign,CTDEPlan
    from hephaestus.state.anvil_ctde import CooperativeJournal
    from hephaestus.storage.filesystem import FileSystemArtifactStore
    from hephaestus.storage.sqlite import SQLiteStateRepository
    class TinyPolicy(ScriptedActor):
        def __init__(self,role):
            super().__init__(role)
            self.model=torch.nn.Linear(1,1,bias=False)
            with torch.no_grad():self.model.weight.fill_(-1.)
        def sample(self,obs,seed,max_tokens):
            sample=super().sample(obs,seed,max_tokens)
            return replace(sample,old_logprob=float(self.model.weight.detach().item()))
        def logprob(self,obs,sample):
            return self.model.weight.squeeze()
        def preservation_loss(self,rows):
            w=self.model.weight.squeeze()
            return (w+1)**2,(w+1)**2
    class Replay:
        manifest_ref="sha256:"+"d"*64
        def sample(self,count,seed):return [{"input_ids":[1,2],"assistant_start":1}]*count
        def admits(self,rows):return bool(rows)
    team={r:TinyPolicy(r) for r in ROLES}
    pop=PartnerPopulation(team,{r:[] for r in ROLES})
    plan=CTDEPlan("fixture-five",episodes_per_role=1,alternatives=1,replay_batch=1,
                  turn_budget=16,critic_mix=.25,token_budget=256)
    critic=CentralCritic(len(CooperativeEpisode(NeuralSandbox(spec())).critic_features()))
    opts={r:torch.optim.SGD(a.model.parameters(),lr=.01) for r,a in team.items()}
    journal=CooperativeJournal(SQLiteStateRepository(tmp_path/"state.sqlite"),
        FileSystemArtifactStore(tmp_path/"objects"))
    def save(root,actor,optimizer,receipt):
        # Explicit test double for checkpoint serialization, actual model and
        # optimizer updates still take place and are independently checked.
        ident=digest({"role":actor.identity.role,"weight":actor.model.weight.detach().item(),"parent":actor.identity.checkpoint_ref})
        actor.identity=PolicyIdentity(actor.identity.role,ident)
        return {"policy_ref":ident,"test_double":True}
    campaign=CTDECampaign(plan,population=pop,optimizers=opts,critic=critic,
        curriculum=AdaptiveCurriculum(),role_replay={r:Replay() for r in ROLES},journal=journal,
        checkpoint_root=tmp_path/"weights",authorize=lambda ref,phase:ref==plan.ref,
        checkpoint_writer=save)
    result=campaign.run([spec()])[0]
    assert result["actual_actor_optimizer_updates"]==5
    assert set(result["roles"])==set(ROLES)
    assert all(v["policy_ref"]!="sha256:"+"a"*64 for v in result["roles"].values())
    assert len(result["trajectory_refs"])==5 and len(result["credit_refs"])==5
    assert result["production_promotion_authorized"] is False
    assert journal.read(result["result_ref"])["actual_actor_optimizer_updates"]==5

def test_serialized_historical_replay_and_unseen_partners(tmp_path):
    from hephaestus.training.anvil_ctde import replay_document,replay_archived_prefix,compare_unfamiliar_partners
    from hephaestus.state.anvil_ctde import CooperativeJournal
    from hephaestus.storage.filesystem import FileSystemArtifactStore
    from hephaestus.storage.sqlite import SQLiteStateRepository
    team={r:ScriptedActor(r) for r in ROLES}
    trace=rollout(CooperativeEpisode(NeuralSandbox(spec()),turn_budget=10),team,15)
    doc=json.loads(json.dumps(trace.document()))
    assert replay_document(doc).score==trace.score
    journal=CooperativeJournal(SQLiteStateRepository(tmp_path/"s.sqlite"),FileSystemArtifactStore(tmp_path/"objects"))
    ref=journal.retain("historical-fixture",doc)
    restored=replay_archived_prefix(journal,ref,1)
    assert restored.state_ref()==digest(trace.transitions[1].prefix)
    unfamiliar={r:ScriptedActor(r,"e") for r in ROLES}
    report=compare_unfamiliar_partners([spec(split="development")],team,team,unfamiliar,
        {r:[team[r].identity.checkpoint_ref] for r in ROLES},episode_budgets={"turn_budget":10})
    assert all(v["ties"]==1 for v in report["reports"].values())
    with pytest.raises(PermissionError):
        compare_unfamiliar_partners([spec(split="development")],team,team,team,
            {r:[team[r].identity.checkpoint_ref] for r in ROLES})
    journal.begin_epoch("history",0,"sha256:"+"f"*64,ref)
    with pytest.raises(PermissionError):journal.begin_epoch("history",0,"sha256:"+"f"*64,ref)
