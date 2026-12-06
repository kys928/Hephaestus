"""Operator launch 2026-11-29: distinct authorization, immutable predecessor records."""
import json
from hashlib import sha256
from hephaestus.providers.runpod.anvil_renewed_allocation import (
    RenewedAnvilAllocation, APPROVAL as PRIOR_APPROVAL, PLAN,
)
from hephaestus.providers.runpod.anvil_live_retention import AnvilRetainedWriter
from hephaestus.providers.runpod.anvil_live_lease import AnvilPodIdentity
from hephaestus.storage.verified import canonical_bytes

APPROVAL="operator-20261129-resume-one-gpu-0.65-usd-2400s"
PRIOR_ACTIVATION="3473737ca5571b6a9ef18b19a409327eb1ae41bc"
PRIOR_POD="wzn7u6paax3phw"
PRIOR_PACKET="sha256:80e0d70a0920c5ba64286d23404c239c2163e505c2345f102f4a73279f9e4baf"
PRIOR_REVIEW="sha256:9c995d8162720a8f1348e9ba69e5b399d03b74710c345b4025b885d0f2c9d5c0"


class OperatorAnvilAllocation(AnvilRetainedWriter):
    def __init__(self,client,bucket,activation,approval):
        super().__init__(client,bucket,activation)
        if approval!=APPROVAL or activation==PRIOR_ACTIVATION:
            raise PermissionError("exact operator launch authorization required")
        self.prior=RenewedAnvilAllocation(client,bucket,PRIOR_ACTIVATION,PRIOR_APPROVAL)
        self.prior_intent_hash=None

    def _allocation_key(self,plan_ref):
        if plan_ref!=PLAN:
            raise PermissionError("operator launch bound to frozen plan")
        return super()._allocation_key(plan_ref).removesuffix(".json")+"/"+APPROVAL+".json"

    def verify_previous(self,provider):
        self.prior.verify_previous(provider)
        old=self.prior.allocation_intent(PLAN)
        if not old or old.get("activation")!=PRIOR_ACTIVATION or old.get("operation_id")!=AnvilPodIdentity(PRIOR_ACTIVATION).operation_id:
            raise PermissionError("previous allocation intent missing or differs")
        terminal=self.prior.read_message("terminal-request")
        review=self.prior.read_message("terminal-review")
        if (terminal.get("known_pod_ids")!=[PRIOR_POD] or terminal.get("primary_cleanup_confirmed") is not True
                or terminal.get("packet_ref")!=PRIOR_PACKET or review.get("review_ref")!=PRIOR_REVIEW):
            raise PermissionError("prior exact terminal evidence differs")
        with self.prior.open(PRIOR_PACKET) as stream:
            packet=json.load(stream)
        with self.prior.open(PRIOR_REVIEW) as stream:
            reviewed=json.load(stream)
        if packet.get("accepted_count")!=0 or packet.get("primary_cleanup_confirmed") is not True:
            raise PermissionError("previous scientific frontier not empty and closed")
        if AnvilPodIdentity(PRIOR_ACTIVATION)._known_live(provider,{PRIOR_POD}):
            raise PermissionError("previous exact Pod is not absent")
        self.prior_intent_hash=sha256(canonical_bytes(old)).hexdigest()

    def allocation_intent(self,plan_ref):
        doc=super().allocation_intent(plan_ref)
        if doc is not None and (doc.get("approval")!=APPROVAL or not isinstance(doc.get("previous_intent_sha256"),str)
                or len(doc["previous_intent_sha256"])!=64
                or (self.prior_intent_hash is not None and doc["previous_intent_sha256"]!=self.prior_intent_hash)):
            raise PermissionError("new intent lacks exact predecessor binding")
        return doc

    def consume_allocation(self,plan_ref,document):
        if self.prior_intent_hash is None or document.get("maximum_usd")!="0.65" or document.get("maximum_pods")!=1:
            raise PermissionError("operator launch scope or predecessor verification differs")
        return super().consume_allocation(plan_ref,dict(document,approval=APPROVAL,
            previous_intent_sha256=self.prior_intent_hash))
