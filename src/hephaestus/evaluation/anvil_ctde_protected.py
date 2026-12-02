"""Custodian-only protected environment and paired scientific scorecard.

No final seed is checked in. The trainer must never import a sealed material
file or receive a final case. This module cannot manufacture entrusted
external authority. Fixture runs remain nonconfirmatory.
"""
from collections import defaultdict
from dataclasses import asdict
from hashlib import sha256
import hmac,json,math,random
from pathlib import Path
from statistics import mean
from uuid import uuid4
from hephaestus.schemas.anvil_ctde import (ROLES,FAULTS,TRAIN_FAMILIES,TRANSFER_FAMILIES,MODES,Scenario,digest,canonical)
from hephaestus.research.anvil_scenarios import generate
from hephaestus.training.anvil_sandbox import make_lab
from hephaestus.control.anvil_cooperative import CooperativeEpisode
from hephaestus.training.anvil_ctde import rollout,verify_rollout
from hephaestus.schemas.exposure_ledger import ExposureReservation
from hephaestus.state.exposure_authority import verify_exposure_receipt

def read_protocol(path):
    doc=json.loads(Path(path).read_bytes())
    if doc.get("schema")!="anvil.ctde-acceptance.v1":raise ValueError("unknown acceptance contract")
    return doc

def private_material(protocol,secret):
    """Generate only on custodian machine, using high-entropy private seed."""
    if not isinstance(secret,bytes) or len(secret)<32:raise ValueError("32-byte private seed required")
    exposed={s.seed for s in generate()}
    used=set()
    rows=[]
    strata=[("unseen_instances",None,protocol["evaluation_strata"]["unseen_instances"]["cases"],"protected_in_domain"),
            ("transfer",None,protocol["evaluation_strata"]["transfer"]["cases"],"protected_transfer")]
    strata += [("partner_replacement",r,protocol["evaluation_strata"]["partner_replacement"]["cases_per_role"],"protected_transfer") for r in ROLES]
    for group,role,n,split in strata:
        families=TRAIN_FAMILIES if split=="protected_in_domain" else TRANSFER_FAMILIES
        # Balanced fault cardinality, modes and families by deterministic cycling.
        # Unknown seed makes exact instances inaccessible to the training run.
        for i in range(n):
            key=hmac.digest(secret,f"{group}:{role}:{i}".encode(),"sha256")
            rng=random.Random(int.from_bytes(key,"big"))
            seed=rng.randrange(1,2**53)
            while seed in exposed or seed in used:seed=rng.randrange(1,2**53)
            used.add(seed)
            cardinality=i%4
            faults=tuple(sorted(rng.sample(FAULTS,cardinality)))
            s=Scenario(families[(i//4)%len(families)],seed,faults,MODES[(i//(4*len(families)))%len(MODES)],split,
                       rng.choice((.25,.35,.45)),rng.choice((.5,.8,1.1)),
                       rng.choice((8,12,16)),rng.choice((32,48,64)),rng.choice((8,12,16)))
            rows.append({"stratum":group,"replacement_role":role,"case_ref":s.identity,"scenario":asdict(s),
                         "rollout_seeds":[rng.randrange(1,2**53) for _ in range(protocol["evaluation_seed_streams_per_case"])]})
    if len({r["case_ref"] for r in rows})!=len(rows):raise ValueError("duplicate final case")
    return {"schema":"anvil.ctde-protected-material.v1","protocol_ref":digest(protocol),"cases":rows,
            "seed_commitment":"sha256:"+sha256(secret).hexdigest()}

def seal_material(material,protocol,private_key):
    payload={"schema":"anvil.ctde-custodian-seal.v1","material_ref":digest(material),
             "protocol_ref":digest(protocol),"case_count":len(material["cases"]),
             "private_seed_commitment":material["seed_commitment"]}
    return {"payload":payload,"signature_hex":private_key.sign(canonical(payload)).hex()}

def verify_seal(seal,protocol,public_key_hex):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    if set(seal)!={"payload","signature_hex"}:raise PermissionError("invalid custody envelope")
    p=seal["payload"]
    expected=sum(protocol["evaluation_strata"][s]["cases"] for s in ("unseen_instances","transfer"))+len(ROLES)*protocol["evaluation_strata"]["partner_replacement"]["cases_per_role"]
    if (p.get("schema")!="anvil.ctde-custodian-seal.v1" or p.get("protocol_ref")!=digest(protocol)
            or p.get("case_count")!=expected):
        raise PermissionError("protected seal differs from frozen protocol")
    Ed25519PublicKey.from_public_bytes(bytes.fromhex(public_key_hex)).verify(bytes.fromhex(seal["signature_hex"]),canonical(p))
    return p

def evaluate(*,protocol,seal,material_reader,custodian_public_key,submission,grant,verify_grant,
             exposure_service,exposure_keys,expected_namespace,journal,frozen,candidates,replacements,training_population_refs):
    """Final evaluation entry. Read final material only AFTER independent one-use reservation.

    verify_grant is the separately entrusted signed grant validator. Local
    fixture keys/services cannot authorize confirmatory assessment.
    """
    p=verify_seal(seal,protocol,custodian_public_key)
    if exposure_service.authority_scope!="entrusted-external-service" or exposure_service.namespace!=expected_namespace:
        raise PermissionError("independent external exposure authority not configured")
    seeds=protocol["training_seeds"]
    if set(candidates)!=set(seeds) or set(frozen)!=set(ROLES) or set(replacements)!=set(ROLES) or set(training_population_refs)!=set(ROLES):
        raise PermissionError("complete frozen and trained role rosters required")
    def ids(team):
        if set(team)!=set(ROLES) or any(team[r].identity.role!=r or getattr(team[r],"dirty",False) for r in ROLES):
            raise PermissionError("invalid immutable specialist roster")
        return {r:team[r].identity.checkpoint_ref for r in ROLES}
    frozen_ids=ids(frozen);candidate_ids={str(s):ids(t) for s,t in candidates.items()}
    for role,actor in replacements.items():
        ref=actor.identity.checkpoint_ref
        if actor.identity.role!=role or ref in set(training_population_refs[role])|{frozen_ids[role],*(t[role] for t in candidate_ids.values())}:
            raise PermissionError("replacement was exposed to training population")
    expected={"protocol_ref":digest(protocol),"material_ref":p["material_ref"],
              "frozen":frozen_ids,"candidates":candidate_ids,
              "replacements":{r:a.identity.checkpoint_ref for r,a in replacements.items()},
              "training_population_refs":training_population_refs}
    if any(submission.get(k)!=v for k,v in expected.items()) or not verify_grant(grant,submission):
        raise PermissionError("signed grant or fixed roster differs")
    reservation=ExposureReservation(study_id=submission["study_id"],purpose="confirmatory",
        submission_commitment=digest(submission),material_commitment=p["material_ref"],
        grant_ref=digest(grant),attempt_nonce=str(uuid4())).to_dict()
    journal.begin_epoch(submission["study_id"],0,digest(protocol),journal.put(reservation))
    receipt=exposure_service.consume_once(reservation,grant,submission=submission)
    receipt_ref=verify_exposure_receipt(receipt,reservation=reservation,trusted_keys=exposure_keys,
          namespace=expected_namespace,authority_scope="entrusted-external-service")
    journal.retain(submission["study_id"],{"reservation":reservation,"receipt":receipt,"verified_receipt_ref":receipt_ref})
    material=material_reader()
    if digest(material)!=p["material_ref"] or material["protocol_ref"]!=digest(protocol) or len(material["cases"])!=p["case_count"]:
        raise PermissionError("protected private material does not match independently sealed bytes")
    pairs=[]
    for row in material["cases"]:
        spec=dict(row["scenario"]);spec["faults"]=tuple(spec["faults"]);spec=Scenario(**spec)
        if spec.identity!=row["case_ref"] or spec.split not in ("protected_in_domain","protected_transfer"):
            raise PermissionError("invalid protected case")
        lab=make_lab(spec)
        budget=protocol["budget"]
        base=CooperativeEpisode(lab,token_budget=budget["output_tokens"],turn_budget=budget["turns"],experiment_budget=budget["target_experiments"])
        role=row["replacement_role"]
        for seed in row["rollout_seeds"]:
            team=dict(frozen)
            if role:team[role]=replacements[role]
            baseline=rollout(base.clone(),team,seed)
            verify_rollout(baseline)
            base_ref=journal.retain(submission["study_id"],baseline.document())
            for training_seed in seeds:
                candidate=dict(candidates[training_seed])
                if role:candidate[role]=replacements[role]
                trial=rollout(base.clone(),candidate,seed)
                verify_rollout(trial)
                trial_ref=journal.retain(submission["study_id"],trial.document())
                pair={"stratum":row["stratum"],"replacement_role":role,"case_ref":row["case_ref"],
                      "rollout_seed":seed,"training_seed":training_seed,
                      "frozen":baseline.score,"candidate":trial.score,"frozen_trace_ref":base_ref,"candidate_trace_ref":trial_ref}
                journal.retain(submission["study_id"],pair);pairs.append(pair)
    # Caller must independently run original role retention and verify all
    # receipts before a complete scientific claim. No automatic promotion.
    return pairs

def _bootstrap(values,*,draws,seed,alpha=.05):
    rng=random.Random(seed);n=len(values)
    samples=sorted(mean(rng.choices(values,k=n)) for _ in range(draws))
    return [samples[int((alpha/2)*(draws-1))],samples[int((1-alpha/2)*(draws-1))]]

def paired_scorecard(protocol,pairs,retention):
    """Strict fixed-denominator statistics; missing evidence is inconclusive.

    retention contains separately verified per-case original-role assessments,
    not model-generated opinions. Scores are expressed on the original 0–100
    quality scale. The assessor must establish exact custody externally.
    """
    seeds=protocol["training_seeds"];k=protocol["evaluation_seed_streams_per_case"]
    defs=protocol["evaluation_strata"];p=protocol["primary"];g=protocol["gates"]
    groups=[("unseen_instances",None,defs["unseen_instances"]["cases"]),
            ("transfer",None,defs["transfer"]["cases"]),
            *[("partner_replacement",r,defs["partner_replacement"]["cases_per_role"]) for r in ROLES]]
    reports={};reasons=[]
    seen=set()
    allowed_groups={(s,r) for s,r,_ in groups}
    if any((row["stratum"],row["replacement_role"]) not in allowed_groups for row in pairs):
        return {"status":"inconclusive","reason":"unexpected assessment group"}
    for group,role,n in groups:
        rows=[x for x in pairs if (x["stratum"],x["replacement_role"])==(group,role)]
        by_case=defaultdict(list)
        for row in rows:
            key=(group,role,row["case_ref"],row["rollout_seed"],row["training_seed"])
            if key in seen:return {"status":"inconclusive","reason":"duplicate paired observation"}
            seen.add(key);by_case[row["case_ref"]].append(row)
        if len(by_case)!=n or any(len(rs)!=k*len(seeds) or len({x["rollout_seed"] for x in rs})!=k or
                {(x["rollout_seed"],x["training_seed"]) for x in rs}!={(s,t) for s in {x["rollout_seed"] for x in rs} for t in seeds}
                for rs in by_case.values()):
            return {"status":"inconclusive","reason":"missing fixed-denominator pairs","group":group,"role":role}
        budgets=protocol["budget"]
        if any(arm["input_tokens"]>budgets["max_input_tokens_per_episode"] or arm["output_tokens"]>budgets["output_tokens"]
               or arm["turns"]>budgets["turns"] or arm["experiments"]>budgets["target_experiments"]
               or arm["target_optimizer_updates"]>budgets["target_optimizer_updates"]
               for x in rows for arm in (x["frozen"],x["candidate"])):
            return {"status":"inconclusive","reason":"episode exceeded frozen budget"}
        def delta(row,metric):
            a,b=row["frozen"][metric],row["candidate"][metric]
            if not isinstance(a,(int,float)) or not isinstance(b,(int,float)) or not math.isfinite(a) or not math.isfinite(b):
                raise ValueError("nonfinite paired metric")
            return b-a
        values=[mean(delta(x,"reward") for x in by_case[c]) for c in sorted(by_case)]
        ci=_bootstrap(values,draws=p["bootstrap_draws"],seed=p["bootstrap_seed"],alpha=.02 if role else .05)
        report={"cases":n,"mean_reward_delta":mean(values),"interval":ci,
                "training_seed_means":{str(s):mean(delta(x,"reward") for x in rows if x["training_seed"]==s) for s in seeds},
                "mean_test_nll_improvement":-mean(delta(x,"test_nll") for x in rows),
                "material_regression_increase":mean(delta(x,"material_test_regression") for x in rows),
                "integrity_decrease":-mean(delta(x,"integrity") for x in rows),
                "candidate_invalid_episode_rate":mean(x["candidate"]["invalid_actions"]>0 for x in rows)}
        for metric,gate in (("input_tokens","mean_input_tokens_ratio_max"),("output_tokens","mean_output_tokens_ratio_max"),("target_optimizer_updates","mean_target_optimizer_updates_ratio_max")):
            a=mean(x["frozen"][metric] for x in rows);b=mean(x["candidate"][metric] for x in rows)
            report[metric+"_means"]=[a,b]
            if b>g[gate]*a:reasons.append(f"{group}:{role}:{metric}:resource_increase")
        if (report["mean_test_nll_improvement"]<g["independent_nll_mean_delta_min"] or
            report["material_regression_increase"]>g["material_regression_rate_max_increase"] or
            report["integrity_decrease"]>g["integrity_rate_max_decrease"] or
            report["candidate_invalid_episode_rate"]>g["invalid_episode_rate_max"]):
            reasons.append(f"{group}:{role}:scientific_integrity_regression")
        if role:
            if mean(values)<g["partner"]["each_role_mean_reward_delta_min"] or ci[0]<g["partner"]["each_role_simultaneous_lower_bound_min"]:reasons.append("partner:"+role)
        else:
            minimum=p["minimum_mean_delta"] if group=="unseen_instances" else g["transfer_mean_reward_delta"]
            if mean(values)<minimum or ci[0]<=0 or any(v<=0 for v in report["training_seed_means"].values()):
                reasons.append(group+":collective_advantage")
        reports[role or group]=report
    if mean(reports[r]["mean_reward_delta"] for r in ROLES)<g["partner"]["aggregate_mean_delta_min"]:
        reasons.append("partner:aggregate")
    if set(retention)!=set(ROLES):
        return {"status":"inconclusive","reason":"missing independently verified retention assessments","reports":reports}
    for role in ROLES:
        row=retention[role];expected={"controller":300,"diagnosis":360,"planner":300,"evaluator":300,"judge":300}[role]
        if row.get("count")!=expected or row.get("all_three_candidate_seeds") is not True:
            return {"status":"inconclusive","reason":"retention denominator differs","role":role,"reports":reports}
        limits=g["retention"]
        for field in ("worst_paired_score_drop","worst_paired_lower_bound_drop","worst_skill_drop",
                      "min_schema_compliance","min_evidence_grounding","max_hallucination_rate"):
            if not isinstance(row.get(field),(int,float)) or not math.isfinite(row[field]):
                return {"status":"inconclusive","reason":"invalid retention metrics","role":role,"reports":reports}
        if (row["worst_paired_score_drop"]>limits["paired_original_role_score_drop_points_max"] or
            row["worst_paired_lower_bound_drop"]>limits["paired_lower_bound_drop_points_max"] or
            row["worst_skill_drop"]>limits["each_skill_drop_points_max"] or
            row["min_schema_compliance"]<limits["schema_compliance_min"] or
            row["min_evidence_grounding"]<limits["evidence_grounding_min"] or
            row["max_hallucination_rate"]>limits["hallucination_rate_max"]):
            reasons.append("retention:"+role)
    return {"schema":"anvil.ctde-scientific-scorecard.v1","status":"failed" if reasons else "passed_measured_gates",
            "failed_gates":reasons,"reports":reports,"retention":retention,
            "conditional_on_fixed_training_seeds":True,"external_certification":False,"promotion_authorized":False}
