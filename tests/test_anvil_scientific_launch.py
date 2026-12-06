"""Offline fixture for cross-investigation launch closure. No provider calls."""
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import json
import pytest
from hephaestus.control.anvil_live import publish
from hephaestus.control.anvil_live_review import OffPodAuthority
from hephaestus.providers.runpod.anvil_launch_journal import AnvilLaunchJournal
from hephaestus.providers.runpod.anvil_live_lease import AnvilPodIdentity
from hephaestus.providers.runpod.anvil_live_retention import AnvilRetainedWriter
from hephaestus.schemas.anvil_operator_launch import AnvilPredecessor, AnvilOperatorLaunch
from hephaestus.storage.filesystem import FileSystemArtifactStore
from hephaestus.storage.verified import canonical_bytes

ROOT=Path(__file__).resolve().parents[1]
def plan(filename):
    return json.loads((ROOT/"configs/research"/filename).read_bytes())["plan"]["ref"]
V1=plan("anvil_diagnosis_planner_first_live_v1.json")
V2=plan("anvil_diagnosis_planner_scientific_v2.json")


class Missing(Exception):
    response={"Error":{"Code":"NoSuchKey"}}


class S3:
    def __init__(self): self.data={}
    def head_object(self,*,Bucket,Key):
        if (Bucket,Key) not in self.data: raise Missing()
    def get_object(self,*,Bucket,Key):
        self.head_object(Bucket=Bucket,Key=Key)
        return {"Body":BytesIO(self.data[Bucket,Key])}
    def put_object(self,*,Bucket,Key,Body,**kw):
        self.data[Bucket,Key]=Body


def test_separate_plan_can_follow_signed_nonempty_predecessor(tmp_path):
    ed=pytest.importorskip("cryptography.hazmat.primitives.asymmetric.ed25519")
    authority=OffPodAuthority(ed.Ed25519PrivateKey.generate())
    s3=S3()
    prior=AnvilRetainedWriter(s3,"cviwpryzao","a"*40)
    identity=AnvilPodIdentity("a"*40)
    store=FileSystemArtifactStore(tmp_path/"objects")
    packet={"schema":"anvil.scientific-review-packet.v1","plan_ref":V1,"frontier":"sha256:"+"c"*64,
            "accepted_count":1,"primary_cleanup_confirmed":True}
    packet_ref=publish(store,packet)
    review=authority.sign(store,{"schema":"anvil.execution-review.v1","plan_ref":V1,
        "packet_ref":packet_ref,"frontier":packet["frontier"],"accepted_count":1,
        "independent_restore":True,"independent_cleanup_confirmed":True,"execution_authorized":False})
    for ref in (packet_ref,review):prior.retain(ref,store)
    prior.publish_message("ready",{"activation":"a"*40,"plan_ref":V1,
        "public_key_hex":authority.verifier.public_key_hex,"public_key_ref":authority.verifier.public_key_ref})
    prior.publish_message("terminal-request",{"known_pod_ids":["fixture123"],"packet_ref":packet_ref,"primary_cleanup_confirmed":True})
    prior.publish_message("terminal-review",{"review_ref":review})
    previous=AnvilPredecessor("operator-old","a"*40,"fixture123",packet_ref,review,V1,1)
    launch=AnvilOperatorLaunch("operator-new",V2,"0.65",2400,1,"cmw51pjsk000007l9a0mv1jga","cviwpryzao",previous)
    old_intent={"schema":"anvil.first-live-allocation-intent.v1","plan_ref":V1,
                "approval":previous.execution_id,"activation":"a"*40,"operation_id":identity.operation_id}
    old_key=prior._allocation_key(V1).removesuffix(".json")+"/operator-old.json"
    s3.put_object(Bucket=prior.bucket,Key=old_key,Body=canonical_bytes(old_intent))
    class Provider:
        def list_pods(self):return []
        def get_pod(self,pod_id):
            from hephaestus.providers.runpod.execution import RunPodApiError
            # Verify previous absence through exact-ID GET, not a list omission.
            raise RunPodApiError("absent",status_code=404)
    provider=Provider()
    journal=AnvilLaunchJournal(s3,prior.bucket,"b"*40,launch)
    journal.verify_previous(provider)
    assert journal.predecessor_intent_sha256==sha256(canonical_bytes(old_intent)).hexdigest()
    assert journal.allocation_intent(V2) is None
    with pytest.raises(ValueError,match="separate investigation"):
        AnvilOperatorLaunch("operator-new",V1,"0.65",2400,1,"cmw51pjsk000007l9a0mv1jga","cviwpryzao",previous)
    from dataclasses import replace
    false_predecessor=replace(previous,accepted_count=0)
    with pytest.raises(PermissionError,match="scientific outcome"):
        AnvilLaunchJournal(s3,prior.bucket,"b"*40,replace(launch,predecessor=false_predecessor)).verify_previous(provider)
    assert s3.data[(prior.bucket,old_key)]==canonical_bytes(old_intent)


def test_select_frozen_bundle_and_additive_scope_sql(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/"scripts"))
    from anvil_operator_launch import bundle_for_plan
    from anvil_neon_bootstrap import register_scope_sql
    assert bundle_for_plan(V1)["schema"]=="anvil.live-inputs.v1"
    assert bundle_for_plan(V2)["schema"]=="anvil.live-inputs.v2"
    with pytest.raises(PermissionError):
        bundle_for_plan("sha256:"+"0"*64)
    sql=register_scope_sql("diagnosis-planner-v2")
    assert "INSERT INTO anvil.writer" in sql and "CREATE" not in sql and "UPDATE" not in sql and "DELETE" not in sql
    with pytest.raises(PermissionError):
        register_scope_sql("diagnosis-planner-v1")
