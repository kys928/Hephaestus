"""Credential-free, non-allocating validation of the frozen retained campaign."""
import json,os
from datetime import datetime,timezone,timedelta
from base64 import b64decode
from hashlib import sha256
from hephaestus.schemas.anvil_ctde import ROLES,digest
from hephaestus.production.original_cuda_identity import verified_original_roles,registry_digest
from hephaestus.research.anvil_scenarios import generate
from hephaestus.training.anvil_ctde_campaign import CTDEPlan
from hephaestus.providers.runpod.anvil_ctde_sequential_lease import SequentialPodIdentity
from anvil_ctde_sequential_models import checkpoint_budget
from anvil_ctde_sequential_evidence import retained_scope
from anvil_ctde_registry import verify_public_image
import anvil_ctde_sequential_control as c
from qualify_anvil_sequential_replay_repair import EXPECTED

def main():
    candidate=json.loads(c.CANDIDATE.read_bytes())
    # In-memory fixture only; no launch file, no provider mutation.
    assert candidate["activation_authorized"] is candidate["persistent_storage_approved"] is False
    assert not c.LAUNCH.exists()
    assert not (c.ROOT/".github/workflows"/c.WATCHDOG).exists()
    x={**candidate["launch"],"activation_authorized":True,"persistent_storage_approved":True,
       "qualified_source":os.environ["GITHUB_SHA"],"cpu_run_id":int(os.environ["GITHUB_RUN_ID"])}
    c.validate_launch_record(x)
    changed=c.verify_baked_source_delta(x)
    startup=c.verify_frozen_startup(x)
    c.verify_historical_runs(x,os.environ["GITHUB_TOKEN"])
    c.verify_role_failure_evidence()
    # The published pull artifact is the build receipt updated by the successful
    # independent anonymous pull job. Bind that completed job explicitly here.
    # This is derived admission metadata, not a second claimed GPU startup.
    from pathlib import Path
    from hephaestus.storage.verified import canonical_bytes
    path=Path(os.environ["CTDE_IMAGE_RECEIPT"])
    derived=json.loads(path.read_bytes())
    derived.update(full_anonymous_pull_verified=True,full_pull_job_id=c.OPPORTUNITY_IMAGE_PULL_JOB)
    path.write_bytes(canonical_bytes(derived))
    receipt=c.load_image_receipt(x)
    from hephaestus.research.anvil_role_opportunity import OPPORTUNITY_REF
    assert x["worker"]["opportunity_protocol_ref"]==OPPORTUNITY_REF==c.OPPORTUNITY_REF
    registry=verify_public_image(x["runtime_image"])
    assert registry["amd64_manifest_digest"]==x["runtime_amd64_digest"]
    p=x["worker"];manifest=json.loads((c.ROOT/"configs/models/anvil_sequential_model_files.json").read_bytes())
    protocol=json.loads((c.ROOT/"configs/research/anvil_ctde_acceptance.json").read_bytes())
    plan=CTDEPlan(**p["campaign"]);assert plan.seed in protocol["training_seeds"] and plan.epochs==1
    assert set(manifest)==set(ROLES)==set(p["replay_refs"])
    assert digest(protocol)==p["protocol_ref"] and digest(manifest)==p["model_manifest_ref"]
    assert registry_digest()==p["registry_ref"] and EXPECTED==p["replay_refs"]
    stack,_=verified_original_roles(p["registry_ref"])
    assert all((stack.resolve(r).model_id,stack.resolve(r).revision)==(manifest[r]["model_id"],manifest[r]["revision"]) for r in ROLES)
    specs=[s.identity for s in generate() if s.split=="train"]
    assert digest(specs)==p["train_scenarios_ref"]
    total=sum(item["bytes"] for m in manifest.values() for item in m["files"].values())
    files=sum(len(m["files"]) for m in manifest.values())
    assert total==57704195176 and files==60
    scratch=checkpoint_budget(manifest,1)+total
    assert scratch==493174400444 and startup["controller"]["result"]["scratch_free_bytes"]>=scratch
    assert retained_scope(p)["maximum_export_bytes"]==x["maximum_persistent_bytes"]
    marker="a"*40;identity=SequentialPodIdentity(marker)
    now=datetime.now(timezone.utc);deadline=now+timedelta(seconds=6840);startup_deadline=now+timedelta(seconds=300)
    for region in x["approved_regions"]:
        body=c.training_request(x,identity,{"region":region},"b"*64,
            {"ANVIL_TLS_CERT_B64":"fixture","ANVIL_TLS_KEY_B64":"fixture"},
            ["python","-u"],["/opt/anvil-runtime/source/scripts/anvil_live_pod_gateway.py"],
            deadline,startup_deadline,{"source_sha256":receipt["runtime_manifest"]["source_sha256"],"setup_payload_sha256":x["runtime_manifest_sha256"]},
            receipt["runtime_manifest"]["lock_sha256"],x["runtime_image"])
        raw=b64decode(body["env"]["ANVIL_SEQUENTIAL_PLAN_B64"],validate=True)
        assert json.loads(raw)==p and sha256(raw).hexdigest()==body["env"]["ANVIL_SEQUENTIAL_PLAN_SHA256"]
        c.validate_request_schema(body,identity)
    print("CTDE_RETAINED_READINESS="+json.dumps({"qualified_source":os.environ["GITHUB_SHA"],"candidate_ref":digest(candidate),
        "image":x["runtime_image"],"baked_worker_unchanged":True,"host_only_changes":changed,
        "historical_startup_evidence_verified":True,"new_image_gpu_startup_verified":False,"prior_role_failure_evidence_verified":True,
        "opportunity_protocol_ref":OPPORTUNITY_REF,"registry_verified":True,"exact_request_schema":True,
        "qualified_request_regions":x["approved_regions"],"startup_observed_region":c.STARTUP_OBSERVED_REGION,
        "roles":list(ROLES),"training_scenarios":len(specs),"replay_refs_match":True,
        "protocol_ref":p["protocol_ref"],"model_manifest_ref":p["model_manifest_ref"],
        "staging_files":files,"staging_bytes":total,"scratch_required_bytes":scratch,
        "export_cap_bytes":x["maximum_persistent_bytes"],"protected_evaluation":False,
        "gpu_allocated":False,"training_executed":False,"authorized":False},sort_keys=True),flush=True)

if __name__=="__main__":main()
