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
    body={"schema":"anvil.ctde-disposable-evidence.v1","result":result,
          "frontier_ref":chain[-1]["frontier_ref"],"frontier":frontier,
          "role_update_receipts":receipts,"trajectory_summaries":traces,"credit_records":credits,
          "full_raw_trajectories_retained":False,"full_checkpoint_files_retained":False,
          "scientific_claim":False}
    raw=canonical(body)
    if len(raw)>maximum_bytes:raise ValueError("compact evidence exceeds receipt ceiling")
    return {"document":body,"sha256":digest(body),"bytes":len(raw)}
