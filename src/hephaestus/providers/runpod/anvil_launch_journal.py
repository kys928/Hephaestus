"""Reusable operator allocations using the existing single-writer Anvil journal."""

from hashlib import sha256

from hephaestus.control.anvil_attestation import AnvilAuthority
from hephaestus.providers.runpod.anvil_live_lease import AnvilPodIdentity
from hephaestus.providers.runpod.anvil_live_retention import AnvilRetainedWriter
from hephaestus.storage.verified import canonical_bytes, read_verified_json


class AnvilLaunchJournal(AnvilRetainedWriter):
    def __init__(self, client, bucket, activation, launch):
        super().__init__(client, bucket, activation)
        self.launch = launch
        if activation == launch.predecessor.activation or bucket != launch.regional_volume:
            raise PermissionError("launch differs from the authorized execution scope")
        self.predecessor_intent_sha256 = None

    def _allocation_key(self, plan_ref):
        if plan_ref != self.launch.plan_ref:
            raise PermissionError("operator launch is bound to the frozen plan")
        prefix = super()._allocation_key(plan_ref).removesuffix(".json")
        return f"{prefix}/{self.launch.execution_id}.json"

    def allocation_intent(self, plan_ref):
        document = super().allocation_intent(plan_ref)
        if document is not None and (
            document.get("approval") != self.launch.execution_id
            or document.get("maximum_usd") != self.launch.maximum_usd
            or document.get("maximum_pods") != self.launch.maximum_pods
            or (self.predecessor_intent_sha256 is not None
                and document.get("previous_intent_sha256") != self.predecessor_intent_sha256)
        ):
            raise PermissionError("existing launch intent differs from the authorized scope")
        return document

    def verify_previous(self, provider):
        previous = self.launch.predecessor
        plan_ref = previous.plan_ref or self.launch.plan_ref
        prior = AnvilRetainedWriter(self.client, self.bucket, previous.activation)
        key = super()._allocation_key(plan_ref).removesuffix(".json") + f"/{previous.execution_id}.json"
        intent = prior.read_allocation(key, plan_ref)
        identity = AnvilPodIdentity(previous.activation)
        if not intent or any(intent.get(key) != value for key, value in {
            "approval": previous.execution_id,
            "activation": previous.activation,
            "operation_id": identity.operation_id,
        }.items()):
            raise PermissionError("predecessor allocation intent differs")
        terminal = prior.read_message("terminal-request")
        ready = prior.read_message("ready")
        if (
            terminal.get("known_pod_ids") != [previous.pod_id]
            or terminal.get("packet_ref") != previous.packet_ref
            or terminal.get("primary_cleanup_confirmed") is not True
            or ready.get("plan_ref") != plan_ref
            or ready.get("activation") != previous.activation
            or prior.read_message("terminal-review").get("review_ref") != previous.review_ref
        ):
            raise PermissionError("predecessor terminal evidence differs")
        packet = read_verified_json(prior, previous.packet_ref)
        if (packet.get("plan_ref") != plan_ref or packet.get("accepted_count") != previous.accepted_count
                or packet.get("primary_cleanup_confirmed") is not True):
            raise PermissionError("predecessor retained scientific outcome differs from the declared closure")
        if previous.accepted_count and plan_ref == self.launch.plan_ref:
            raise PermissionError("a nonempty prior scientific frontier cannot be restarted")
        AnvilAuthority(ready["public_key_hex"], ready["public_key_ref"]).verify(
            prior, previous.review_ref, schema="anvil.execution-review.v1", expected={
                "plan_ref": plan_ref,
                "packet_ref": previous.packet_ref,
                "frontier": packet["frontier"],
                "accepted_count": previous.accepted_count,
                "independent_restore": True,
                "independent_cleanup_confirmed": True,
                "execution_authorized": False,
            }
        )
        if identity._known_live(provider, {previous.pod_id}):
            raise PermissionError("predecessor Pod remains active")
        self.predecessor_intent_sha256 = sha256(canonical_bytes(intent)).hexdigest()

    def consume_allocation(self, plan_ref, document):
        if self.predecessor_intent_sha256 is None or (
            document.get("maximum_usd") != self.launch.maximum_usd
            or document.get("maximum_pods") != self.launch.maximum_pods
            or document.get("lease_seconds") != self.launch.lease_seconds
        ):
            raise PermissionError("predecessor verification or new allocation scope differs")
        return super().consume_allocation(plan_ref, dict(
            document, approval=self.launch.execution_id,
            previous_intent_sha256=self.predecessor_intent_sha256,
        ))
