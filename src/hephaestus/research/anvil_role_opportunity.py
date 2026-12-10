"""Prospective training-only role-opportunity bootstrap.

This is not the frozen free-start CTDE protocol. The curriculum creates an
explicit legal prefix, independent of hidden fault labels, before the first
sampled anchor action. Scripted actions have no policy sample, logprob, or
optimizer credit. The existing environment and counterfactual reward remain
unchanged. No provider, deployment, or training activation authority.
"""
from hephaestus.schemas.anvil_ctde import ROLES,digest
from hephaestus.control.anvil_cooperative import CooperativeEpisode
from hephaestus.training.anvil_sandbox import NeuralSandbox
from hephaestus.training.anvil_ctde import rollout,verify_rollout,counterfactual_advantages

PREFIXES={
    "judge":(),
    "diagnosis":(("judge","begin"),),
    "planner":(("judge","begin"),("diagnosis","pass")),
    "controller":(("judge","begin"),("diagnosis","pass"),("planner","propose:matched_continue")),
    "evaluator":(("judge","begin"),("diagnosis","pass"),("planner","propose:matched_continue"),("controller","execute")),
}

OPPORTUNITY_PROTOCOL={
    "schema":"anvil.role-opportunity-training.v1",
    "prefixes":{r:[list(x) for x in PREFIXES[r]] for r in ROLES},
    "reserved_budget_units_per_scripted_action":1,
    "scripted_actor_credit":False,
    "scripted_model_tokens":0,
    "selection":"one fixed seeded opportunity per anchor in ROLES order",
    "credit":"original sampled anchor counterfactual advantage; original independent terminal reward",
    "evaluation":"free_start_unchanged",
    "scientific_claim":False,
}
OPPORTUNITY_REF=digest(OPPORTUNITY_PROTOCOL)

def prepare_opportunity(spec,anchor,*,token_budget=8192,turn_budget=32,experiment_budget=4):
    if spec.split!="train" or anchor not in ROLES:
        raise PermissionError("role opportunities restricted to admitted training scenarios")
    if turn_budget<=len(PREFIXES[anchor]) or token_budget<=len(PREFIXES[anchor]):
        raise ValueError("no decision budget after curriculum setup")
    if anchor in ("controller","evaluator") and experiment_budget<1:
        raise ValueError("approval and evaluation opportunities require sandbox experiment budget")
    ep=CooperativeEpisode(NeuralSandbox(spec),token_budget=token_budget,
        turn_budget=turn_budget,experiment_budget=experiment_budget)
    initial_ref=ep.state_ref()
    actions=[]
    for role,option in PREFIXES[anchor]:
        if ep.terminal or ep.active_role!=role or option not in ep.allowed():
            raise PermissionError("scripted prefix not admitted by finite authority")
        action={"option":option,"rationale":"Training curriculum setup, not model-generated.",
                "evidence_refs":[],"prediction":"inconclusive"}
        # The existing state contract requires positive token accounting.
        # Reserve one budget unit per scripted action; this is not a sampled token.
        ep.step(action,token_count=1)
        actions.append({"role":role,"action":action,"reserved_budget_units":1})
    if ep.terminal or ep.active_role!=anchor:
        raise RuntimeError("curriculum failed to reach anchor")
    receipt={"schema":"anvil.role-opportunity-prefix.v1","scenario_ref":spec.identity,
        "anchor":anchor,"initial_state_ref":initial_ref,"prefix_state_ref":ep.state_ref(),
        "scripted_actions":actions,"reserved_budget_units":len(actions),
        "scripted_model_tokens":0,"scripted_actor_credit":False,
        "target_experiments":ep.lab.experiments,"protocol":"role_opportunity_bootstrap_v1"}
    return ep,receipt

def collect_opportunity(spec,anchor,team,seed,*,alternatives=1,retain_branch=None,on_trace=None,**budgets):
    """Actual sampled decisions, from an explicitly marked training prefix."""
    ep,receipt=prepare_opportunity(spec,anchor,**budgets)
    state=ep.state()
    trace=rollout(ep,team,seed)
    verify_rollout(trace,initial_prefix=state)
    if not trace.transitions or trace.transitions[0].role!=anchor:
        raise RuntimeError("anchor model had no sampled decision")
    if digest(trace.transitions[0].prefix)!=receipt["prefix_state_ref"]:
        raise PermissionError("sampled trajectory prefix differs")
    if on_trace is not None:on_trace(trace,receipt)
    credits=counterfactual_advantages(trace,team,samples=alternatives,
        max_branches=ep.turn_budget*alternatives,anchor=anchor,retain_branch=retain_branch)
    if not credits or any(row["role"]!=anchor or trace.transitions[row["transition"]].role!=anchor
                         for row in credits):
        raise RuntimeError("anchor credit missing or misassigned")
    return trace,credits,receipt
