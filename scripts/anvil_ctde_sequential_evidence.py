"""Compact receipts for a disposable qualification; never export tensor payloads."""
from hephaestus.schemas.anvil_ctde import ROLES,canonical,digest

RETENTION={"mode":"disposable","retain_weights":False,"retain_optimizer":False,
           "maximum_evidence_bytes":1500000}

def evidence(study,results,*,maximum_bytes):
    if maximum_bytes!=RETENTION["maximum_evidence_bytes"] or len(results)!=1:
        raise ValueError("one bounded disposable round required")
    result=results[0];journal=study.journal
    if set(result["roles"])!=set(ROLES) or result["actual_actor_optimizer_updates"]!=5:
        raise PermissionError("incomplete cooperative population")
    chain=study.frontiers.frontiers()
    if len(chain)!=2:raise PermissionError("expected initial and committed frontier")
    frontier=journal.read(chain[-1]["frontier_ref"])
    if frontier["current"]!={r:result["roles"][r]["policy_ref"] for r in ROLES}:
        raise PermissionError("published population differs")
    receipts={r:journal.read(result["roles"][r]["receipt_ref"]) for r in ROLES}
    if any(not row["checkpoint"]["cold_reload_verified"] or row["receipt"]["changed_parameters"]<=0
           for row in receipts.values()):
        raise PermissionError("missing actual updates or cold reload")
    traces=[]
    for ref in result["trajectory_refs"]:
        doc=journal.read(ref)
        traces.append({"ref":ref,"seed":doc["seed"],"team":doc["team"],"score":doc["score"],
             "transitions":[{"role":t["role"],"sample_ref":digest(t["sample"]),
                 "action":t["sample"]["action"],"old_logprob":t["sample"]["old_logprob"],
                 "generated_tokens":len(t["sample"]["generated_ids"])} for t in doc["transitions"]]})
    credits={ref:journal.read(ref) for ref in result["credit_refs"]}
    opportunity=getattr(study,"opportunity_protocol_ref",None)
    if opportunity:
        from hephaestus.research.anvil_role_opportunity import OPPORTUNITY_REF
        if (opportunity!=OPPORTUNITY_REF or len(credits)!=5 or {r["anchor"] for r in credits.values()}!=set(ROLES)
            or any(r.get("opportunity_protocol_ref")!=opportunity or not r["alternatives"]
                or r["scripted_prefix"]["scripted_actor_credit"] is not False for r in credits.values())):
            raise PermissionError("opportunity evidence incomplete")
    body={"schema":"anvil.ctde-disposable-evidence.v1","result":result,
          "frontier_ref":chain[-1]["frontier_ref"],"frontier":frontier,
          "role_update_receipts":receipts,"trajectory_summaries":traces,"credit_records":credits,
          "full_raw_trajectories_retained":False,"full_checkpoint_files_retained":False,
          "scientific_claim":False}
    if opportunity:body["opportunity_protocol_ref"]=opportunity
    raw=canonical(body)
    if len(raw)>maximum_bytes:raise ValueError("compact evidence exceeds receipt ceiling")
    return {"document":body,"sha256":digest(body),"bytes":len(raw)}


# Proposed retained first-round scope. This is a contract, not spending authority.
RETAINED={"mode":"retained_one_round","retain_weights":True,"retain_optimizer":True,
          "maximum_evidence_bytes":1500000,"maximum_export_bytes":360_000_000_000,
          "review_seconds":600,"export_reserve_seconds":1800}

def retained_scope(plan):
    """Exact separate retained scope; no implicit upgrade from disposable."""
    if plan.get("retention")!=RETAINED or plan.get("campaign",{}).get("epochs")!=1:
        raise PermissionError("retained one-round scope differs")
    if plan.get("protected_evaluation") is not False or plan.get("production_promotion") is not False:
        raise PermissionError("exploratory training only")
    if "export" in plan:raise PermissionError("export destination derived from activation, not supplied")
    return RETAINED.copy()

def validate_export_receipt(doc,*,frontier_ref,activation,maximum_bytes):
    import re
    if (not re.fullmatch(r"[a-f0-9]{40}",activation)
        or not isinstance(doc,dict) or doc.get("frontier_ref")!=frontier_ref
        or doc.get("readback_verified") is not True
        or not re.fullmatch(r"sha256:[a-f0-9]{64}",doc.get("population_export_ref",""))
        or type(doc.get("total_bytes")) is not int or not 0<doc["total_bytes"]<=maximum_bytes
        or doc.get("destination")!="/workspace-global/anvil-ctde-population-exports-v1/"+activation):
        raise PermissionError("retained population export evidence differs")
    return doc
