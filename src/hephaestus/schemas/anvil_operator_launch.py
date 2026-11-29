"""Scope of an explicit operator launch of the frozen Anvil investigation."""

from dataclasses import dataclass
from decimal import Decimal
import json
import re

from hephaestus.schemas.anvil import require_digest


def require_execution_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-z0-9][a-z0-9.-]{7,95}", value):
        raise ValueError("operator execution identifier must be bounded")


@dataclass(frozen=True, slots=True)
class AnvilPredecessor:
    execution_id: str
    activation: str
    pod_id: str
    packet_ref: str
    review_ref: str
    plan_ref: str | None = None  # Explicit predecessor plan for a new investigation.
    accepted_count: int = 0

    def __post_init__(self):
        require_execution_id(self.execution_id)
        if not re.fullmatch(r"[0-9a-f]{40}", self.activation):
            raise ValueError("predecessor requires an immutable activation commit")
        if not re.fullmatch(r"[A-Za-z0-9]{4,40}", self.pod_id):
            raise ValueError("predecessor requires the exact previous Pod")
        require_digest(self.packet_ref)
        require_digest(self.review_ref)
        if self.plan_ref is not None:
            require_digest(self.plan_ref)
        if type(self.accepted_count) is not int or not 0 <= self.accepted_count <= 4:
            raise ValueError("predecessor admitted count must be exact and bounded")
        if self.accepted_count and self.plan_ref is None:
            raise ValueError("nonempty predecessor requires explicit plan identity")


@dataclass(frozen=True, slots=True)
class AnvilOperatorLaunch:
    execution_id: str
    plan_ref: str
    maximum_usd: str
    lease_seconds: int
    maximum_pods: int
    global_volume: str
    regional_volume: str
    predecessor: AnvilPredecessor
    cpu_run_id: int | None = None
    overlay_sha256: str | None = None

    def __post_init__(self):
        require_execution_id(self.execution_id)
        require_digest(self.plan_ref)
        if self.execution_id == self.predecessor.execution_id:
            raise ValueError("a new launch must have a distinct execution identifier")
        if self.predecessor.accepted_count and self.predecessor.plan_ref == self.plan_ref:
            raise ValueError("nonempty predecessor requires a separate investigation plan")
        if not re.fullmatch(r"0\.[0-9]{2}", self.maximum_usd) or not 0 < self.budget <= Decimal("0.65"):
            raise ValueError("operator launch exceeds the inherited cost envelope")
        if type(self.lease_seconds) is not int or not 0 < self.lease_seconds <= 2400:
            raise ValueError("operator launch exceeds the inherited lease envelope")
        if type(self.maximum_pods) is not int or self.maximum_pods != 1:
            raise ValueError("one GPU Pod is allowed per operator launch")
        if (self.cpu_run_id is None) != (self.overlay_sha256 is None):
            raise ValueError("qualification run and overlay digest must be supplied together")
        if self.cpu_run_id is not None and (
            type(self.cpu_run_id) is not int or self.cpu_run_id <= 0
            or not re.fullmatch(r"[0-9a-f]{64}", self.overlay_sha256)
        ):
            raise ValueError("CPU qualification requires exact run and overlay identities")

    @property
    def budget(self):
        return Decimal(self.maximum_usd)

    @property
    def maximum_rate(self):
        return self.budget * Decimal(3600) / Decimal(self.lease_seconds)

    @classmethod
    def read(cls, path):
        document = json.loads(path.read_bytes())
        if document.pop("schema") != "anvil.operator-launch.v1":
            raise ValueError("unexpected operator launch schema")
        predecessor = AnvilPredecessor(**document.pop("predecessor"))
        return cls(predecessor=predecessor, **document)
