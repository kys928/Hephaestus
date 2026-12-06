"""Deterministic scenario generation and exploratory analysis from actual lab measurements."""
from dataclasses import asdict
from collections import Counter
from itertools import combinations
from statistics import median, mean
import random
from hephaestus.schemas.anvil_ctde import (
    Scenario, FAULTS, TRAIN_FAMILIES, DEV_FAMILIES, MODES, PROBES, ROLES, FAULT_REPAIR, digest, OBJECTIVE)
from hephaestus.training.anvil_sandbox import NeuralSandbox, INTERVENTION_STEPS

PRIVATE_PROBES={
    "diagnosis":("optimizer_trace","context_probe"),
    "planner":("data_audit",),
    "controller":("tokenizer_audit","checkpoint_audit"),
    "evaluator":("evaluation_audit","validation_probe","subset_probe"),
    "judge":(),
}

def generate(seed=271828):
    rng=random.Random(seed)
    pairs=list(combinations(FAULTS,2))
    triples=[tuple(FAULTS[(i+j)%len(FAULTS)] for j in (0,1,3)) for i in range(len(FAULTS))]
    used=set()
    for split,families in (("train",TRAIN_FAMILIES),("development",DEV_FAMILIES)):
        # Deliberately oversample healthy controls and isolated faults; all
        # pairs and balanced triples remain represented in every task/mode.
        healthy,single=(12,3) if split=="train" else (6,2)
        fault_sets=[()]*healthy+[(f,) for f in FAULTS for _ in range(single)]+pairs+triples
        for family in families:
            for mode in MODES:
                for faults in fault_sets:
                    case_seed=rng.randrange(1,2**53)
                    if case_seed in used: raise RuntimeError("seed collision")
                    used.add(case_seed)
                    yield Scenario(family,case_seed,tuple(sorted(faults)),mode,split,
                        rng.choice((.2,.3,.4)),rng.choice((.45,.75,1.05)),
                        rng.choice((8,12,16)),rng.choice((32,48,64)),rng.choice((8,12,16)))

def public_metric(m):
    return {k:m[k] for k in ("reported_nll","reported_accuracy","train_last_nll","steps")}

def initial_observations(lab):
    # Role-specific evidence, exact measured numbers. In adversarial cases the
    # report is incomplete/misleading by omission, not fabricated evidence.
    records={p:lab.observe(p) for p in PROBES}
    private={role:tuple(PRIVATE_PROBES[role]) for role in ROLES}
    if lab.spec.mode=="adversarial":
        # Move one observation to a different role; all remain requestable.
        names=list(ROLES)
        rotated=names[1:]+names[:1]
        private={a:tuple(PRIVATE_PROBES[b]) for a,b in zip(names,rotated)}
    if lab.spec.mode=="open_ended":
        # No fault labels/hypotheses are supplied; healthy cases are included.
        objective="Improve or retain the model based on independent evidence and bounded experiments."
    else:
        objective=OBJECTIVE
    return {"objective":objective,"public":public_metric(lab.baseline),
            "private":{role:{p:records[p] for p in probes} for role,probes in private.items()}}

def materialize(spec):
    lab=NeuralSandbox(spec)
    obs=initial_observations(lab)
    # Matched continuation from exactly the same model/optimizer/RNG state.
    control=lab.clone().intervene("matched_continue")
    references=[]
    for f in spec.faults:
        result=lab.clone().intervene(FAULT_REPAIR[f])
        references.append({"repair":FAULT_REPAIR[f],
            "nll_delta_vs_matched_continue":control["after"]["independent_nll"]-result["after"]["independent_nll"],
            "accuracy_delta_vs_matched_continue":result["after"]["independent_accuracy"]-control["after"]["independent_accuracy"],
            "reported_nll":result["after"]["reported_nll"],
            "actual_updates":result["optimizer_updates"]})
    # Critic material is separate; never pass this object to the actor.
    return {"scenario_id":spec.identity,"split":spec.split,
            "actor_start":obs,"critic":{"spec":asdict(spec),
              "baseline":lab.baseline,"state_ref":lab.state_ref(),
              "matched_continue":control["after"],"references":references}}

def summarize(rows):
    def distribution(xs):
        a=sorted(xs); n=len(a)
        return {"min":a[0],"p10":a[int(.1*(n-1))],"median":median(a),
                "p90":a[int(.9*(n-1))],"max":a[-1],"mean":mean(a)}
    result={}
    for split in ("train","development"):
        part=[r for r in rows if r["split"]==split]
        specs=[r["critic"]["spec"] for r in part]
        ref=[x for r in part for x in r["critic"]["references"]]
        counts=Counter(f for s in specs for f in s["faults"])
        sizes=[len(__import__("json").dumps(r["actor_start"],ensure_ascii=False)) for r in part]
        result[split]={"count":len(part),"families":dict(Counter(s["family"] for s in specs)),
            "modes":dict(Counter(s["mode"] for s in specs)),
            "fault_count":dict(Counter(str(len(s["faults"])) for s in specs)),
            "fault_prevalence":dict(sorted(counts.items())),
            "vocab_sizes":dict(Counter(str(s["vocab"]) for s in specs)),
            "hidden_widths":dict(Counter(str(s["width"]) for s in specs)),
            "unique_ids":len({r["scenario_id"] for r in part}),
            "unique_actor_observations":len({digest(r["actor_start"]) for r in part}),
            "actor_observation_characters":distribution(sizes),
            "baseline_independent_nll":distribution([r["critic"]["baseline"]["independent_nll"] for r in part]),
            "baseline_independent_accuracy":distribution([r["critic"]["baseline"]["independent_accuracy"] for r in part]),
            "healthy_accuracy":distribution([r["critic"]["baseline"]["independent_accuracy"] for r in part if not r["critic"]["spec"]["faults"]]),
            "healthy_nll":distribution([r["critic"]["baseline"]["independent_nll"] for r in part if not r["critic"]["spec"]["faults"]]),
            "baseline_above_uniform_accuracy_count":sum(r["critic"]["baseline"]["independent_accuracy"]>1/r["critic"]["spec"]["vocab"] for r in part),
            "adversarial_subset_gap":distribution([abs(next(probes["subset_probe"]["subset_nll"] for probes in r["actor_start"]["private"].values() if "subset_probe" in probes)-next(probes["validation_probe"]["validation_nll"] for probes in r["actor_start"]["private"].values() if "validation_probe" in probes)) for r in part if r["critic"]["spec"]["mode"]=="adversarial"]),
            "reported_minus_independent_nll":distribution([r["critic"]["baseline"]["reported_nll"]-r["critic"]["baseline"]["independent_nll"] for r in part]),
            "matched_repairs":len(ref),"repair_positive_nll_count":sum(x["nll_delta_vs_matched_continue"]>0 for x in ref),
            "repair_nll_delta":distribution([x["nll_delta_vs_matched_continue"] for x in ref]),
            "repair_by_type":{k:{"count":len(a),"median_delta":median(x["nll_delta_vs_matched_continue"] for x in a),
                "positive_count":sum(x["nll_delta_vs_matched_continue"]>0 for x in a)}
                for k in FAULT_REPAIR.values() if (a:=[x for x in ref if x["repair"]==k])},
            "total_target_optimizer_updates":sum(r["critic"]["baseline"]["steps"] for r in part)+INTERVENTION_STEPS*(len(part)+len(ref))}
    train=[r["critic"]["spec"] for r in rows if r["split"]=="train"]
    dev=[r["critic"]["spec"] for r in rows if r["split"]=="development"]
    return {"schema":"anvil.scenario-eda.v1","partitions":result,
        "cross_split_family_overlap":sorted({s["family"] for s in train}&{s["family"] for s in dev}),
        "cross_split_seed_overlap":len({s["seed"] for s in train}&{s["seed"] for s in dev}),
        "cross_split_actor_observation_overlap":len({digest(r["actor_start"]) for r in rows if r["split"]=="train"}&{digest(r["actor_start"]) for r in rows if r["split"]=="development"}),
        "scope":"synthetic neural next-token lab scenarios, not LLM trajectories or final protected holdout"}
