"""Read-only post-hoc Anvil development evaluation, not a deployment controller."""
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from statistics import mean, median
import json
from hephaestus.schemas.anvil_ctde import ROLES, DEV_FAMILIES, MODES, digest
from hephaestus.research.anvil_scenarios import generate
from hephaestus.training.anvil_sandbox import NeuralSandbox
from hephaestus.training.anvil_ctde import rollout, verify_rollout, replay_document
from hephaestus.control.anvil_cooperative import CooperativeEpisode

PIN = "0cac5f6c272a06f4f5a4872507c9bee287ff4cf6"
RECOVERY = "b99b7440abf1491a9385245636890aa8097ba021"
TRAINED = dict(zip(ROLES, ["sha256:"+x for x in (
"de22aa4efb5492ad02a8e0c6edd2747d8dfe3a6062155127fe65c0bff67de308",
"6ea615f84e0c18e2fd994af435b6fee49e6843326a0830971c985293666ee22e",
"bad20aa6fa09ff57653cb9ee75f8d8fc247915b12ca72cbdf528c08cdfb33178",
"e169bd7df5ba4231a19dfa0e11897acaca2145a00b3f30953b1f53607fea89c7",
"062e9f2d23033949d9238412e8ffd4c83fef02e362e1873e0905fbc66e190a6c")], strict=True))
ARMS = ("original","trained",*("swap_"+r for r in ROLES))
SEED = 271828
BUDGET = dict(turn_budget=32, token_budget=8192, experiment_budget=4)

def original_refs(registry_bytes):
    if sha256(registry_bytes).hexdigest() != "b48e3bb7cdc7f397cbdfb99384786c0d4b9c81e5ef0d404df6575f5a34a01b7d": raise PermissionError("pinned registry bytes differ")
    registry=json.loads(registry_bytes)["roles"]
    if set(registry)!=set(ROLES): raise ValueError("registry role roster differs")
    return {r:digest(dict(model_id=registry[r]["model_id"],base_revision=registry[r]["revision"],
                           adapter_sha256=registry[r]["adapter"]["sha256"],update_mode="full")) for r in ROLES}

def selected_cases():
    dev=[s for s in generate(SEED) if s.split=="development"]
    out=[]
    for fam in DEV_FAMILIES:
        for mode in MODES:
            for n in (0,1):
                subset=[s for s in dev if s.family==fam and s.mode==mode and len(s.faults)==n]
                out.append(min(subset,key=lambda s: digest({"selection":"anvil-eval-20261223", "id":s.identity})))
    assert len(out)==12 and len({s.identity for s in out})==12
    return out

def freeze(registry_bytes):
    original=original_refs(registry_bytes)
    if set(original.values()) & set(TRAINED.values()): raise ValueError("original and trained overlap")
    teams={"original":original,"trained":TRAINED.copy()}
    teams.update({"swap_"+r:{**original,r:TRAINED[r]} for r in ROLES})
    cases=[]
    for i,spec in enumerate(selected_cases()):
        # Deterministic cyclic run order; not outcome based. All arms use same seed.
        order=ARMS[i%len(ARMS):]+ARMS[:i%len(ARMS)]
        cases.append({"scenario":asdict(spec),"ref":spec.identity,"seed":spec.seed,"order":list(order)})
    return {"schema":"anvil.posthoc-development.v1","source_commit":PIN,"registry_ref":"sha256:"+sha256(registry_bytes).hexdigest(),
            "recovery":RECOVERY,"teams":teams,"cases":cases,"episode_budgets":BUDGET,
            "external_certification":False,"promotion_authorized":False}

def run_frozen(plan,registry_bytes,policy_for,admit_row,retain_row, *, maximum_rows=None):
    """Caller owns private admitted runtime and independent deadline/watchdog.
    policy_for(role,ref) returns frozen inference-only LazyPolicy; admit_row must
    enforce lease and exact resource ownership; retain_row is durable append-only.
    No allocation, model optimization, or privileged actor views here.
    """
    if digest(plan)!=digest(freeze(registry_bytes)): raise PermissionError("plan differs")
    cases={s.identity:s for s in selected_cases()}
    if maximum_rows is not None and (type(maximum_rows) is not int or maximum_rows<2 or maximum_rows>84): raise ValueError("invalid row ceiling")
    scores=[]
    for case in plan["cases"]:
        ep=CooperativeEpisode(NeuralSandbox(cases[case["ref"]]),**BUDGET)
        initial=ep.state()
        for arm in case["order"]:
            if maximum_rows is not None and len(scores)>=maximum_rows: return summarize(plan,scores)
            if admit_row(case["ref"],arm) is not True: raise PermissionError("row not admitted")
            refs=plan["teams"][arm]
            team={r:policy_for(r,refs[r]) for r in ROLES}
            if any(team[r].identity.checkpoint_ref!=refs[r] or team[r].identity.role!=r or getattr(team[r],"dirty",False) for r in ROLES):
                raise PermissionError("actor identity differs")
            trace=rollout(ep.clone(),team,case["seed"],retain_prefix=False)
            verify_rollout(trace,initial_prefix=initial)
            row={"case":case["ref"],"arm":arm,"seed":case["seed"],"initial":initial,"trace":trace.document()}
            replay_document(row["trace"],initial_prefix=row["initial"])
            if retain_row(row) is not True: raise RuntimeError("row not durably retained")
            scores.append(row)
    return summarize(plan,scores)

def summarize(plan,rows):
    expected={(c["ref"],a) for c in plan["cases"] for a in c["order"]}
    cases={c["ref"]:c for c in plan["cases"]}
    by={}
    for row in rows:
        key=(row["case"],row["arm"])
        if key not in expected or key in by: raise ValueError("unexpected/duplicate row")
        trace=replay_document(row["trace"],initial_prefix=row["initial"])
        if trace.team!=plan["teams"][row["arm"]] or trace.seed!=cases[row["case"]]["seed"] or row["seed"]!=trace.seed:
            raise PermissionError("trace team or seed differs")
        # independently regenerate initial state to reject mismatched pairing
        spec=next(s for s in selected_cases() if s.identity==row["case"])
        ep=CooperativeEpisode(NeuralSandbox(spec),**BUDGET)
        if digest(ep.state())!=digest(row["initial"]): raise PermissionError("initial state differs")
        by[key]=trace.score
    reports={}
    for arm in ARMS[1:]:
        pairs=[]
        for c in plan["cases"]:
            ref=c["ref"]
            if (ref,"original") not in by or (ref,arm) not in by: continue
            a,b=by[(ref,"original")],by[(ref,arm)]
            pairs.append({"scenario_ref":ref,"baseline":a,"candidate":b,
                          "reward_delta":b["reward"]-a["reward"],"nll_delta":a["test_nll"]-b["test_nll"]})
        delta=[p["reward_delta"] for p in pairs]
        reports[arm]={"n":len(pairs),"pairs":pairs,
                      "mean_reward_delta":mean(delta) if delta else None,
                      "median_reward_delta":median(delta) if delta else None,
                      "mean_nll_delta":mean(p["nll_delta"] for p in pairs) if delta else None,
                      "wins":sum(x>0 for x in delta),"losses":sum(x<0 for x in delta),"ties":sum(x==0 for x in delta)}
    return {"schema":"anvil.posthoc-development-report.v1","plan_ref":digest(plan),"expected_rows":len(expected),
            "completed_rows":len(by),"complete":set(by)==expected,"reports":reports,
            "external_certification":False,"promotion_authorized":False}
