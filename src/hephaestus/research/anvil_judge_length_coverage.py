"""Prospective training-only Judge length coverage design; no sampling or allocation.

Selection is metadata-stratified before any model generation. Review contexts
are produced by the real finite sandbox, not authored model outputs. No change
to actor prompt, grammar, sampler, EOS, numerical tolerance or reward.
"""
from dataclasses import dataclass
from hashlib import sha256
from hephaestus.schemas.anvil_ctde import (
    TRAIN_FAMILIES, MODES, MAX_NEW_TOKENS, digest, canonical,
)
from hephaestus.research.anvil_scenarios import generate
from hephaestus.research.anvil_role_opportunity import prepare_opportunity
from hephaestus.training.anvil_ctde import slot_seed

TRAIN_REF = "sha256:a1686f8f4a679dac2c659270a2f1c1d0d3501b92e1788b453516af2a51fcc718"
V5_EXCLUDED = frozenset((
    "sha256:00c0d1ee355a01b96edef63c22a79b1de451dfb898d6f0fdb50daa384b156b5e",
    "sha256:00d2007c4a246a6c5ecf0f39483a5ee23c60395158f4d17f3654cd1e1322df25",
))
V5_SEEDS = frozenset((1145883453580235441,210929556018998877,807563615552485384))
DESIGN = {
    "schema": "anvil.judge-length-coverage-design.v1",
    "design_id": "20261211-judge-length-coverage-01",
    "corpus_ref": TRAIN_REF,
    "selection": "first identity in each family/mode/fault-count stratum excluding V5",
    "families": list(TRAIN_FAMILIES),
    "modes": list(MODES),
    "fault_count": "(family_index + mode_index) % 4",
    "phases": ["entry", "review"],
    "scenario_count": 12,
    "sample_count": 24,
    "seed_rule": "sha256(design_id:scenario_ref:phase) first 15 hex; canonical slot_seed",
    "review_prefix": ["judge:begin", "diagnosis:share first visible legal probe or pass",
                      "planner:propose:matched_continue", "controller:execute",
                      "evaluator:report_inconclusive"],
    "scripted_model_tokens": 0,
    "scripted_actor_credit": False,
    "sample_cap": 384,
    "minimum_valid_natural_eos_tokens": 64,
    "likelihood_tolerance": "max(0.1, 0.002 * tokens)",
    "judge_optimizer_steps": 0,
    "teacher_rows": 4,
    "persistent_model_writes": False,
    "protected_evaluation": False,
    "production_qualification": False,
    "early_stop_on_coverage": False,
    "replacement_samples": False,
    "forced_continuation": False,
    "sampler_or_prompt_changes": False,
}
DESIGN_REF = digest(DESIGN)


@dataclass(frozen=True)
class Opportunity:
    spec: object
    phase: str
    seed: int
    prefix_ref: str
    observation: dict
    receipt: dict


def select_specs():
    specs = [s for s in generate() if s.split == "train"]
    if digest([s.identity for s in specs]) != TRAIN_REF:
        raise PermissionError("admitted train corpus differs")
    selected = []
    for i, family in enumerate(TRAIN_FAMILIES):
        for j, mode in enumerate(MODES):
            count = (i+j) % 4
            pool = [s for s in specs if s.family == family and s.mode == mode
                    and len(s.faults) == count and s.identity not in V5_EXCLUDED]
            if not pool:
                raise PermissionError("frozen stratum empty")
            selected.append(min(pool, key=lambda s:s.identity))
    if len(selected) != 12 or len({s.identity for s in selected}) != 12:
        raise PermissionError("scenario roster differs")
    return tuple(selected)


def prepare(spec, phase):
    if spec.split != "train" or phase not in DESIGN["phases"]:
        raise PermissionError("only training entry/review opportunities admitted")
    ep, initial = prepare_opportunity(spec,"judge")
    actions = []
    def step(role, option, *, refs=()):
        if ep.terminal or ep.active_role != role or option not in ep.allowed():
            raise PermissionError("scripted prefix not admitted by finite authority")
        if any(ref not in ep.visible(role) for ref in refs):
            raise PermissionError("scripted evidence not visible")
        action = {"option": option, "rationale": "Training-only scripted setup; not model-generated.",
                  "evidence_refs": list(refs), "prediction": "inconclusive"}
        ep.step(action,token_count=1)
        if ep.invalid_actions or ep.terminal:
            raise PermissionError("scripted prefix invalid")
        actions.append({"role":role,"action":action,"reserved_budget_units":1})
    if phase == "review":
        step("judge","begin")
        shares=sorted(x for x in ep.allowed() if x.startswith("share:"))
        share=shares[0] if shares else "pass"
        step("diagnosis",share,refs=(share.split(":",1)[1],) if shares else ())
        step("planner","propose:matched_continue")
        step("controller","execute")
        step("evaluator","report_inconclusive")
    if ep.active_role != "judge" or ep.phase != phase or ep.terminal:
        raise PermissionError("Judge opportunity differs")
    expected = int(phase == "review")
    if ep.lab.experiments != expected or len(ep.interventions) != expected:
        raise PermissionError("sandbox experiment count differs")
    obs = ep.observation()
    # Privileged critic spec and truth are not copied into the actor view.
    if obs["role"] != "judge" or obs["phase"] != phase:
        raise PermissionError("actor observation differs")
    seed_material = f'{DESIGN["design_id"]}:{spec.identity}:{phase}'
    base_seed = int(sha256(seed_material.encode()).hexdigest()[:15],16)
    seed = slot_seed(base_seed,"judge",ep.visits["judge"])
    if seed in V5_SEEDS:
        raise PermissionError("prior sampling seed collision")
    receipt = {"schema":"anvil.judge-length-opportunity.v1","design_ref":DESIGN_REF,
               "scenario_ref":spec.identity,"phase":phase,"initial_state_ref":initial["initial_state_ref"],
               "prefix_state_ref":ep.state_ref(),"observation_ref":digest(obs),
               "scripted_actions":actions,"reserved_budget_units":len(actions),
               "scripted_model_tokens":0,"scripted_actor_credit":False,
               "sandbox_experiments":ep.lab.experiments,
               "sandbox_optimizer_updates":sum(r["optimizer_updates"] for r in ep.interventions),
               "seed":seed}
    return Opportunity(spec,phase,seed,receipt["prefix_state_ref"],obs,receipt)


def opportunities():
    rows = tuple(prepare(spec,phase) for spec in select_specs() for phase in DESIGN["phases"])
    if len(rows) != 24 or len({r.seed for r in rows}) != 24 or len({r.prefix_ref for r in rows}) != 24:
        raise PermissionError("frozen opportunity identity differs")
    return rows


def manifest(rows):
    if len(rows) != 24:
        raise PermissionError("incomplete opportunity roster")
    # No actor input, private evidence or generated output in this manifest.
    return {"schema":"anvil.judge-length-coverage-manifest.v1","design":DESIGN,"design_ref":DESIGN_REF,
            "rows":[{"scenario_ref":r.spec.identity,"family":r.spec.family,"mode":r.spec.mode,
                     "fault_count":len(r.spec.faults),"phase":r.phase,"seed":r.seed,
                     "prefix_ref":r.prefix_ref,"observation_ref":r.receipt["observation_ref"],
                     "scripted_actions":len(r.receipt["scripted_actions"]),
                     "sandbox_experiments":r.receipt["sandbox_experiments"],
                     "sandbox_optimizer_updates":r.receipt["sandbox_optimizer_updates"],
                     "observation_bytes":len(canonical(r.observation))}
                    for r in rows]}


def coverage_verdict(samples, roster):
    """Pure gate for a future worker, without selecting or replacing outcomes.

    A natural valid EOS sample is established by the actor's existing grammar
    and Action.parse; callers must retain its profile-bound sample receipt.
    """
    if len(roster) != 24 or not isinstance(samples,list) or len(samples) != len(roster):
        raise ValueError("all 24 predetermined attempts are required")
    if len({(r.spec.identity,r.prefix_ref,r.seed) for r in roster})!=24:
        raise ValueError("duplicate roster")
    lengths=[]; valid=[]; by_phase={"entry":[],"review":[]}; seen=set()
    for sample,r in zip(samples,roster,strict=True):
        if (sample["scenario_ref"],sample["prefix_ref"],sample["seed"])!=(r.spec.identity,r.prefix_ref,r.seed):
            raise PermissionError("sample identity or ordering differs")
        if sample["sample_ref"] in seen:
            raise ValueError("duplicate sample")
        seen.add(sample["sample_ref"])
        n=sample["tokens"];finish=sample["finish"]
        if type(n) is not int or not 1<=n<=MAX_NEW_TOKENS or finish not in ("eos","length","invalid"):
            raise ValueError("invalid sample outcome")
        lengths.append(n);by_phase[r.phase].append(n)
        if finish=="eos":valid.append(n)
    return {"samples":len(lengths),"longest_observed":max(lengths),
            "longest_valid_natural_eos":max(valid,default=0),
            "valid_eos":len(valid),"non_eos":len(lengths)-len(valid),
            "phase_lengths":by_phase,"coverage_passed":any(n>=64 for n in valid),
            "production_qualified":False}

# Exact materialized manifest from independent CPU design qualification
# 48677540377 / 149619480483. Do not select again based on model outputs.
FROZEN_ROSTER_REF = "sha256:870ea34065ef0c7a4161a122c5896fad39d962f1da45352b36c9758a7e197e32"

FROZEN_INPUTS_REF = "sha256:d4b3d6e9f9044f15ad53e4627cc79eee294cbd47cd05ee5999f27a09930253ce"

def load_frozen_inputs(raw):
    """Admit exact materialized inputs, independent of BLAS or host CPU.

    The original prefix-state and observation hashes were obtained by executing
    the real legal sandbox. Runtime replays the *same* observations, not a
    numerically close re-creation. Selection, seed rule, and full manifest
    remain independently checked. No relaxation of the original digest.
    """
    import json
    from hephaestus.schemas.anvil_ctde import digest
    doc=json.loads(raw)
    if not isinstance(doc,dict) or digest(doc)!=FROZEN_INPUTS_REF:
        raise PermissionError("frozen input digest differs")
    if set(doc)!={"schema","roster_ref","rows"} or doc["schema"]!="anvil.judge-length-frozen-inputs.v1" or doc["roster_ref"]!=FROZEN_ROSTER_REF or not isinstance(doc["rows"],list) or len(doc["rows"])!=24:
        raise PermissionError("frozen input schema differs")
    specs=select_specs()
    rows=[]
    for row,(spec,phase) in zip(doc["rows"],((s,p) for s in specs for p in DESIGN["phases"]),strict=True):
        if set(row)!={"scenario_ref","phase","seed","prefix_ref","observation","receipt"}:
            raise PermissionError("frozen opportunity schema differs")
        obs=row["observation"];receipt=row["receipt"]
        expected_seed=slot_seed(int(sha256(f'{DESIGN["design_id"]}:{spec.identity}:{phase}'.encode()).hexdigest()[:15],16),"judge",int(phase=="review"))
        if row["scenario_ref"]!=spec.identity or row["phase"]!=phase or type(row["seed"]) is not int or row["seed"]!=expected_seed or row["seed"] in V5_SEEDS:
            raise PermissionError("frozen opportunity identity differs")
        if not isinstance(obs,dict) or obs.get("role")!="judge" or obs.get("phase")!=phase or obs.get("turn")!=(5 if phase=="review" else 0):
            raise PermissionError("frozen actor view differs")
        if receipt["schema"]!="anvil.judge-length-opportunity.v1" or receipt["design_ref"]!=DESIGN_REF or receipt["scenario_ref"]!=spec.identity or receipt["phase"]!=phase or receipt["seed"]!=expected_seed or receipt["prefix_state_ref"]!=row["prefix_ref"] or receipt["observation_ref"]!=digest(obs):
            raise PermissionError("frozen prefix or observation differs")
        if receipt["scripted_model_tokens"]!=0 or receipt["scripted_actor_credit"] is not False or receipt["sandbox_experiments"]!=int(phase=="review"):
            raise PermissionError("frozen setup authority differs")
        if not isinstance(receipt["scripted_actions"],list) or len(receipt["scripted_actions"])!=(5 if phase=="review" else 0) or receipt["reserved_budget_units"]!=len(receipt["scripted_actions"]):
            raise PermissionError("frozen scripted prefix differs")
        rows.append(Opportunity(spec,phase,expected_seed,row["prefix_ref"],obs,receipt))
    if digest(manifest(rows))!=FROZEN_ROSTER_REF:
        raise PermissionError("materialized roster differs from qualified frozen manifest")
    return tuple(rows)

def frozen_opportunities():
    # Deliberately do not run the synthetic target lab here. Its exact original
    # actor-visible output is a retained experimental input.
    from hephaestus.research.anvil_judge_length_frozen_inputs import FROZEN_INPUTS_JSON
    return load_frozen_inputs(FROZEN_INPUTS_JSON)
