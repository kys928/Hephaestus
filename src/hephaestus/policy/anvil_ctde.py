"""Independent finite sandbox authority and outcome-based reward.

No production actions, human approval substitution, or model-generated scoring.
Weights below are explicit research defaults, not empirically tuned constants.
"""
from math import tanh
from hephaestus.schemas.anvil_ctde import FAULTS, REPAIRS, PROBES, MAX_EXPERIMENTS, MAX_TURNS

def action_options(episode, role):
    if role != episode.active_role or episode.terminal:
        return ()
    if episode.phase=="entry":
        return ("begin","finish","stop_unresolved") if episode.stage_records else ("begin","stop_unresolved")
    if episode.phase=="review":
        return ("record_result","challenge_result","finish","stop_unresolved")
    options=["pass"]
    options += [f"request:{p}" for p in PROBES if p not in episode.visible(role)]
    options += [f"share:{p}" for p in sorted(episode.private[role]) if p not in episode.public_evidence]
    options += [f"hypothesis:{f}" for f in FAULTS]
    options += [f"challenge:{i}" for i,m in enumerate(episode.messages)
                if m["role"]!=role and m["option"].startswith(("hypothesis:","propose:"))]
    if role=="planner" and episode.phase=="discussion" and episode.lab.experiments<MAX_EXPERIMENTS:
        options += [f"propose:{p}" for p in (*REPAIRS,"matched_continue")]
    if role=="controller" and episode.phase=="approval":
        options += ["execute","reject_plan"]
    if role=="evaluator" and episode.phase=="evaluation":
        options += ["report_improved","report_regressed","report_inconclusive"]
    if role=="judge" and episode.phase=="discussion":
        options += [f"declare:{f}" for f in FAULTS if f not in episode.declared]
        options += [f"retract:{f}" for f in sorted(episode.declared)]
        options += ["finish","stop_unresolved"]
    return tuple(options)

def score_episode(ep):
    """Terminal critic with privileged test data; never send results to actors."""
    if not ep.terminal:
        raise ValueError("reward is defined on a terminal episode")
    truth=set(ep.lab.spec.faults)
    declared=ep.declared
    if not truth and not declared:
        diagnosis=1.
    elif not truth or not declared:
        diagnosis=0.
    else:
        diagnosis=2*len(truth&declared)/(len(truth)+len(declared))
    recovered=(len(truth-set(ep.lab.faults))/len(truth)) if truth else 1.
    # A matched continuation expends the same actual optimizer-update dose.
    matched=ep.initial_lab.clone()
    for experiment in ep.interventions:
        matched.intervene("matched_continue",dose=experiment["optimizer_updates"])
    final=ep.lab.metrics()
    baseline=ep.initial_lab.baseline
    advantage=matched.metrics()["independent_nll"]-final["independent_nll"]
    progress=baseline["independent_nll"]-final["independent_nll"]
    integrity=1. if not ({"evaluation_leakage","checkpoint_stale"}&ep.lab.faults) else 0.
    false_repairs=sum(not row["applicable"] for row in ep.interventions if row["intervention"]!="matched_continue")
    # Open-ended research is judged by actual improvement, not reproducing
    # a hidden label; injected-fault tasks also reward causal diagnosis.
    causal=.25*diagnosis if ep.lab.spec.mode!="open_ended" else 0.
    recovery=.2*recovered if ep.lab.spec.mode!="open_ended" else 0.
    outcome=causal+recovery+.25*tanh(advantage)+.15*tanh(progress)+.15*integrity
    # An uncorrupted configuration is not necessarily a converged model.
    # Reward empirical improvement, not stopping just because no fault was injected.
    predictions=[row for row in ep.interventions if row["prediction"]!="inconclusive"]
    correct_predictions=sum(row["prediction"]==row["observed_direction"] for row in predictions)
    outcome+=.04*(2*correct_predictions-len(predictions))/max(1,len(ep.interventions))
    penalty=.035*ep.lab.experiments+.004*ep.turn+.05*false_repairs+.10*ep.invalid_actions
    if ep.reason in ("turn_limit","token_limit"): penalty+=.10
    if ep.reason=="stop_unresolved" and truth: penalty+=.05
    # A materially regressed target cannot earn a positive scientific reward
    # merely by naming/removing injected fault flags. Integrity repairs and
    # honest inconclusiveness remain distinguishable in the component scores.
    regressed=progress < -max(.05,.05*baseline["independent_nll"])
    reward=outcome-penalty
    if regressed:reward=min(reward,0.)
    return {"reward":max(-1.,min(1.,reward)),
            "material_test_regression":regressed,"predictions":len(predictions),
            "correct_predictions":correct_predictions,
            "target_optimizer_updates":sum(row["optimizer_updates"] for row in ep.interventions),
            "diagnosis_f1":diagnosis,"resolved_fraction":recovered,
            "test_nll":final["independent_nll"],"test_accuracy":final["independent_accuracy"],
            "nll_advantage_vs_equal_dose":advantage,"nll_progress":progress,
            "integrity":integrity,"unnecessary_repairs":false_repairs,
            "turns":ep.turn,"experiments":ep.lab.experiments,
            "token_budget":ep.token_budget,"tokens_used":ep.tokens_used,
            "termination":ep.reason,"invalid_actions":ep.invalid_actions}
