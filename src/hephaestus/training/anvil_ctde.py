"""Counterfactual population-based CTDE with independent terminal outcomes.

All actors remain independent. Frozen partner policies are held fixed across
counterfactual continuations; global critic features never enter local prompts.
An explicit caller provides admitted actors, role replay, optimizer and budget.
"""
from dataclasses import dataclass,asdict
from hashlib import sha256
from math import isfinite
from statistics import mean
from hephaestus.schemas.anvil_ctde import ROLES,MAX_NEW_TOKENS,digest
from hephaestus.llm.anvil_ctde_actor import PolicySample,schema_for
from hephaestus.control.anvil_cooperative import CooperativeEpisode

def slot_seed(seed,role,visit,branch=0):
    return int(sha256(f"{seed}:{role}:{visit}:{branch}".encode()).hexdigest()[:15],16)

@dataclass(slots=True)
class Transition:
    prefix: dict
    observation: dict
    role: str
    sample: PolicySample
    global_features: list[float]

@dataclass(slots=True)
class Rollout:
    transitions: list[Transition]
    terminal_state: dict
    score: dict
    team: dict
    seed: int
    def document(self):
        return {"schema":"anvil.cooperative-trajectory.v1","seed":self.seed,"team":self.team,
                "transitions":[asdict(t) for t in self.transitions],
                "terminal_state":self.terminal_state,"score":self.score}

def rollout(episode,team,seed,*,first_sample=None,retain_prefix=True):
    if set(team)!=set(ROLES) or any(team[r].identity.role!=r or getattr(team[r],"dirty",False) for r in ROLES):
        raise ValueError("five independent role policies required")
    transitions=[]
    while not episode.terminal:
        role=episode.active_role
        obs=episode.observation()
        prefix=episode.state() if retain_prefix else {}
        features=episode.critic_features()
        cap=min(MAX_NEW_TOKENS,episode.token_budget-episode.tokens_used)
        sample=first_sample if first_sample is not None else team[role].sample(
            obs,slot_seed(seed,role,episode.visits[role]),max_tokens=cap)
        first_sample=None
        if (sample.policy_ref!=team[role].identity.checkpoint_ref or not isfinite(sample.old_logprob)
                or sample.old_logprob>1e-5 or sample.grammar_ref!=digest(schema_for(obs))
                or sample.finish not in ("eos","length","invalid") or not 1<=sample.tokens<=cap):
            raise PermissionError("rollout policy/token provenance differs")
        transitions.append(Transition(prefix,obs,role,sample,features))
        episode.step(sample.action,token_count=sample.tokens)
    score=episode.reward()
    score["input_tokens"]=sum(len(t.sample.prompt_ids) for t in transitions)
    score["output_tokens"]=sum(t.sample.tokens for t in transitions)
    return Rollout(transitions,episode.state(),score,
                   {r:team[r].identity.checkpoint_ref for r in ROLES},seed)

def counterfactual_advantages(trace,team,*,samples=3,max_branches=96,anchor=None,retain_branch=None):
    """Monte Carlo marginal advantage, with matched partner policies and RNG.

    Alternatives are independently sampled from the original acting policy,
    not selected using hidden labels. Subsequent visits use the same per-role
    seed stream. Returns are undiscounted terminal scientific outcomes minus
    actual resource penalties. Alternatives need not be distinct.
    """
    if not 1<=samples<=8 or not 1<=max_branches<=256:
        raise ValueError("invalid counterfactual budget")
    if trace.team!={r:team[r].identity.checkpoint_ref for r in ROLES}:
        raise PermissionError("counterfactual partners changed")
    active=[(i,t) for i,t in enumerate(trace.transitions) if anchor is None or t.role==anchor]
    if len(active)*samples>max_branches:raise PermissionError("counterfactual budget exceeded")
    results=[]
    for i,t in active:
        prefix=CooperativeEpisode.restore(t.prefix)
        if prefix.observation()!=t.observation:raise ValueError("counterfactual local observation changed")
        cap=min(MAX_NEW_TOKENS,prefix.token_budget-prefix.tokens_used)
        alternatives=[]
        for branch in range(1,samples+1):
            alt=team[t.role].sample(t.observation,slot_seed(trace.seed,t.role,prefix.visits[t.role],branch),max_tokens=cap)
            result=rollout(prefix.clone(),team,trace.seed,first_sample=alt,retain_prefix=False)
            verify_rollout(result,initial_prefix=t.prefix)
            branch_ref=(retain_branch({"schema":"anvil.ctde-counterfactual-branch.v1",
                "parent_prefix_ref":digest(t.prefix),"trajectory":result.document()}) if retain_branch else None)
            alternatives.append({"action":alt.action,"return":result.score["reward"],"branch_ref":branch_ref,
                                 "policy_ref":alt.policy_ref,"sample_ref":digest(asdict(alt)),
                                 "terminal_ref":digest(result.terminal_state),
                                 "tokens":result.score["tokens_used"],"experiments":result.score["experiments"]})
        baseline=mean(x["return"] for x in alternatives)
        results.append({"transition":i,"role":t.role,"observed_return":trace.score["reward"],
                        "counterfactual_baseline":baseline,"advantage":trace.score["reward"]-baseline,
                        "prefix_ref":digest(t.prefix),"alternatives":alternatives})
    return results

class CentralCritic:
    """Learned privileged value function; direct outcome is the reward authority."""
    def __init__(self,feature_count,lr=3e-4):
        import torch
        self.model=torch.nn.Sequential(torch.nn.Linear(feature_count,64),torch.nn.Tanh(),
                                      torch.nn.Linear(64,64),torch.nn.Tanh(),torch.nn.Linear(64,1))
        self.optimizer=torch.optim.AdamW(self.model.parameters(),lr=lr)
    def fit(self,traces):
        import torch
        xs=[t.global_features for trace in traces for t in trace.transitions]
        ys=[trace.score["reward"] for trace in traces for t in trace.transitions]
        if not xs:raise ValueError("empty critic batch")
        x=torch.tensor(xs,dtype=torch.float32);y=torch.tensor(ys,dtype=torch.float32)
        loss=torch.nn.functional.mse_loss(self.model(x).squeeze(-1),y)
        self.optimizer.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(),1.)
        self.optimizer.step()
        return float(loss.detach())
    def predict(self,features):
        import torch
        with torch.no_grad():return float(self.model(torch.tensor(features,dtype=torch.float32)).squeeze())

def optimize_role(actor,optimizer,records,replay_rows,*,role_weight=.5,kl_weight=.1,clip=.2,grad_clip=1.,
                  replay_admission=None,repair_cached_likelihood=False):
    """One bounded on-policy update. Original role SFT replay + frozen-teacher KL.

    replay_admission is a caller-provided verified custody checker. No training
    from held-out certification data. The caller must checkpoint and validate
    the updated policy before assigning its new immutable identity.
    """
    import torch
    if not records or not replay_rows or replay_admission is None or not replay_admission(replay_rows):
        raise PermissionError("admitted role replay and on-policy batch required")
    if not (role_weight>0 and kl_weight>0 and 0<clip<1 and grad_clip>0):
        raise ValueError("invalid preservation or optimizer bounds")
    params=[p for p in actor.model.parameters() if p.requires_grad]
    if not params:raise ValueError("no trainable specialist parameters")
    if {id(p) for g in optimizer.param_groups for p in g["params"]}!={id(p) for p in params}:
        raise PermissionError("optimizer owns wrong specialist parameters")
    progress=getattr(actor,"progress",None)
    def observe(phase,done,total):
        if callable(progress):progress(phase,done,total)
    losses=[];repaired=[]
    optimizer.zero_grad(set_to_none=True)
    for index,(transition,advantage) in enumerate(records):
        observe("optimizer_replay",index,len(records))
        if transition.role!=actor.identity.role or not isfinite(advantage):
            raise ValueError("role credit assignment mismatch")
        lp=actor.logprob(transition.observation,transition.sample)
        old=lp.new_tensor(transition.sample.old_logprob)
        # Exact same policy must be used for the first update (small numeric
        # tolerance accounts for cached vs full forward). No stale rollout.
        delta=abs(float((lp-old).detach()))
        tolerance=max(.1,.002*transition.sample.tokens)
        if not torch.isfinite(lp) or delta>tolerance:
            if not repair_cached_likelihood or not torch.isfinite(lp):
                raise ValueError("rollout and differentiable masked likelihood disagree")
            # A shape-dependent BF16 discrepancy does not invalidate the
            # original action/behavior distribution. Recompute that precise
            # cached computation, not a resampled or FP32-rescored action.
            import json,gc
            print("ANVIL_LIKELIHOOD_REPAIR="+json.dumps({"role":actor.identity.role,
                "record":index,"tokens":transition.sample.tokens,"full_delta":delta,
                "tolerance":tolerance,"path":"original_cached_reverse"}),flush=True)
            del lp,old
            gc.collect()
            if torch.cuda.is_available():torch.cuda.empty_cache()
            from hephaestus.llm.anvil_cached_replay import backward_cached
            def objective(logprob):
                prior=logprob.new_tensor(transition.sample.old_logprob)
                ratio=torch.exp(torch.clamp(logprob-prior,-20,20))
                a=logprob.new_tensor(advantage)
                return -torch.minimum(ratio*a,torch.clamp(ratio,1-clip,1+clip)*a)/len(records)
            value,evidence=backward_cached(actor,transition.observation,transition.sample,
                objective,progress=observe)
            evidence.update(full_sequence_absolute_delta=delta,record=index)
            repaired.append(evidence)
            print("ANVIL_LIKELIHOOD_REPAIRED="+json.dumps(evidence,sort_keys=True),flush=True)
            observe("optimizer_backward",index+1,len(records))
            losses.append(value*len(records))
            continue
        ratio=torch.exp(torch.clamp(lp-old,-20,20))
        a=lp.new_tensor(advantage)
        loss=-torch.minimum(ratio*a,torch.clamp(ratio,1-clip,1+clip)*a)
        if not torch.isfinite(loss):raise FloatingPointError("nonfinite cooperative loss")
        observe("optimizer_backward",index,len(records))
        (loss/len(records)).backward()
        observe("optimizer_backward",index+1,len(records))
        losses.append(float(loss.detach()))
    cooperative=mean(losses)
    role_values=[];kl_values=[]
    for index,row in enumerate(replay_rows):
        observe("optimizer_preservation",index,len(replay_rows))
        role_nll,teacher_kl=actor.preservation_loss([row])
        preservation=role_weight*role_nll+kl_weight*teacher_kl
        if not torch.isfinite(preservation):raise FloatingPointError("nonfinite role preservation loss")
        (preservation/len(replay_rows)).backward()
        observe("optimizer_preservation",index+1,len(replay_rows))
        role_values.append(float(role_nll.detach()));kl_values.append(float(teacher_kl.detach()))
    role_nll,teacher_kl=mean(role_values),mean(kl_values)
    total=cooperative+role_weight*role_nll+kl_weight*teacher_kl
    observe("optimizer_clip",0,1)
    norm=torch.nn.utils.clip_grad_norm_(params,grad_clip,error_if_nonfinite=True)
    if hasattr(norm,"full_tensor"):norm=norm.full_tensor()
    if hasattr(actor,"dirty"):actor.dirty=True
    observe("optimizer_step",0,1)
    optimizer.step()
    observe("optimizer_step",1,1)
    receipt={"role":actor.identity.role,"cooperative_loss":cooperative,
            "role_nll":role_nll,"teacher_kl":teacher_kl,
            "total_loss":total,"gradient_norm":float(norm),"optimizer_updates":1,
            "old_policy_ref":actor.identity.checkpoint_ref,"promotion_authorized":False}
    if repair_cached_likelihood:receipt["cached_likelihood_repairs"]=repaired
    return receipt

def compare_teams(specs,frozen,candidate,*,seed=271828,episode_budgets=None):
    """Matched comparison on development scenarios, never used for optimization.

    Held-out teammate comparison uses a different supplied team. True protected
    final evaluation requires separate independent custody, not these public
    development families.
    """
    from hephaestus.training.anvil_sandbox import NeuralSandbox
    budgets=episode_budgets or {}
    pairs=[]
    for spec in specs:
        if spec.split!="development":raise PermissionError("comparison requires held-out development families")
        original=CooperativeEpisode(NeuralSandbox(spec),**budgets)
        a=rollout(original.clone(),frozen,seed,retain_prefix=False)
        b=rollout(original.clone(),candidate,seed,retain_prefix=False)
        pairs.append({"scenario_ref":spec.identity,"frozen":a.score,"candidate":b.score,
                      "reward_delta":b.score["reward"]-a.score["reward"],
                      "nll_delta":a.score["test_nll"]-b.score["test_nll"]})
    if not pairs:raise ValueError("empty paired comparison")
    return {"schema":"anvil.ctde-development-comparison.v1","pairs":pairs,
            "mean_reward_delta":mean(p["reward_delta"] for p in pairs),
            "mean_nll_delta":mean(p["nll_delta"] for p in pairs),
            "wins":sum(p["reward_delta"]>0 for p in pairs),
            "losses":sum(p["reward_delta"]<0 for p in pairs),
            "ties":sum(p["reward_delta"]==0 for p in pairs),
            "external_certification":False,"promotion_authorized":False}

def verify_rollout(trace,*,initial_prefix=None):
    """Cold environment replay from retained initial prefix and exact actions."""
    if not trace.transitions:raise ValueError("empty rollout")
    ep=CooperativeEpisode.restore(initial_prefix if initial_prefix is not None else trace.transitions[0].prefix)
    for t in trace.transitions:
        if ((t.prefix and digest(t.prefix)!=ep.state_ref()) or digest(t.observation)!=digest(ep.observation()) or t.role!=ep.active_role):
            raise ValueError("trajectory state or actor view differs")
        if (trace.team[t.role]!=t.sample.policy_ref or t.sample.grammar_ref!=digest(schema_for(t.observation))
                or not isfinite(t.sample.old_logprob) or not 1<=t.sample.tokens<=min(MAX_NEW_TOKENS,ep.token_budget-ep.tokens_used)):
            raise ValueError("trajectory actor identity or token budget differs")
        ep.step(t.sample.action,token_count=t.sample.tokens)
    if not ep.terminal or ep.state_ref()!=digest(trace.terminal_state):
        raise ValueError("trajectory terminal state differs")
    score=ep.reward()
    score["input_tokens"]=sum(len(t.sample.prompt_ids) for t in trace.transitions)
    score["output_tokens"]=sum(t.sample.tokens for t in trace.transitions)
    if score!=trace.score:raise ValueError("independent terminal score differs")
    return True

def replay_document(document,*,initial_prefix=None):
    if document.get("schema")!="anvil.cooperative-trajectory.v1":
        raise ValueError("invalid trajectory document")
    rows=[]
    for raw in document["transitions"]:
        s=dict(raw["sample"])
        s["prompt_ids"]=tuple(s["prompt_ids"]);s["generated_ids"]=tuple(s["generated_ids"])
        rows.append(Transition(raw["prefix"],raw["observation"],raw["role"],PolicySample(**s),raw["global_features"]))
    trace=Rollout(rows,document["terminal_state"],document["score"],document["team"],document["seed"])
    verify_rollout(trace,initial_prefix=initial_prefix)
    return trace

def replay_archived_prefix(journal,trajectory_ref,transition):
    """Actual historical replay of a retained sandbox investigation."""
    doc=journal.read(trajectory_ref)
    trace=replay_document(doc)
    if type(transition) is not int or not 0<=transition<len(trace.transitions):
        raise ValueError("unknown historical decision")
    return CooperativeEpisode.restore(trace.transitions[transition].prefix)

def compare_unfamiliar_partners(specs,frozen,candidate,unfamiliar,training_population_refs,**kwargs):
    """Matched replacement of the same role in both teams, with no training use."""
    if set(unfamiliar)!=set(ROLES) or set(training_population_refs)!=set(ROLES):
        raise ValueError("five role-specific unseen partner policies required")
    specs=list(specs)
    reports={}
    for role,partner in unfamiliar.items():
        if (partner.identity.role!=role or partner.identity.checkpoint_ref in set(training_population_refs[role])
                or partner.identity.checkpoint_ref in (frozen[role].identity.checkpoint_ref,candidate[role].identity.checkpoint_ref)):
            raise PermissionError("partner was not held out from training")
        a=dict(frozen);b=dict(candidate);a[role]=partner;b[role]=partner
        reports[role]=compare_teams(specs,a,b,**kwargs)
    return {"schema":"anvil.ctde-unfamiliar-partner-comparison.v1","reports":reports,
            "external_certification":False}
