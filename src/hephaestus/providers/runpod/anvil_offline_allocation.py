"""Explicit operator launch after offline dependency qualification.

Keep historical consumption immutable; a new user launch is a new bounded
authorization, not a retry of the old provider create.
"""
import json
from hashlib import sha256
from hephaestus.providers.runpod.anvil_operator_allocation import (
    OperatorAnvilAllocation as PreviousAllocation, APPROVAL as PREVIOUS_APPROVAL, PLAN,
)
from hephaestus.providers.runpod.anvil_live_retention import AnvilRetainedWriter
from hephaestus.providers.runpod.anvil_live_lease import AnvilPodIdentity
from hephaestus.storage.verified import canonical_bytes

APPROVAL="operator-20261129-offline-qualified-one-gpu-0.65-usd-2400s"
PRIOR_ACTIVATION="669959fe1201fc8b863093fdb297cb6192cd9c12"
PRIOR_POD="8y72zr204bv1y2"
PRIOR_PACKET="sha256:896970bc39f0a3b961330b5ae3e449ff62d73d1b5215c39770eecef702816f1d"
PRIOR_REVIEW="sha256:bc584e127f0f23ee2bb2104d2cc0c738db790959585ff660ff29773a39f5958e"


class OperatorAnvilAllocation(AnvilRetainedWriter):
    def __init__(self,client,bucket,activation,approval):
        super().__init__(client,bucket,activation)
        if approval!=APPROVAL or activation==PRIOR_ACTIVATION:
            raise PermissionError("exact current operator launch authorization required")
        self.prior=PreviousAllocation(client,bucket,PRIOR_ACTIVATION,PREVIOUS_APPROVAL)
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
            json.load(stream)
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
