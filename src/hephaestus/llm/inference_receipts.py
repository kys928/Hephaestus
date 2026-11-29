"""Immutable role inference inputs, raw outputs and execution provenance."""
from dataclasses import dataclass, field
import hashlib
from typing import Mapping
from hephaestus.storage.base import ArtifactStore
from hephaestus.storage.verified import read_verified_json
from hephaestus.schemas.anvil_scientific import STAGE, PROTOCOL, RECEIPT_SCHEMA, aliases
from hephaestus.llm.anvil_scientific_protocol import parse_for_stage


@dataclass(frozen=True, slots=True)
class RoleGeneration:
    text: str
    finish_reason: str = "completed"
    metadata: Mapping[str, object] = field(default_factory=dict)


def verify_inference_receipt(store: ArtifactStore, ref: str, contract) -> dict:
    doc = read_verified_json(store, ref)
    v2 = doc.get("stage_name") == STAGE
    expected_schema = RECEIPT_SCHEMA if v2 else "role-inference.v1"
    if (doc.get("schema") != expected_schema or
            hashlib.sha256(doc["prompt"].encode()).hexdigest() != doc["prompt_sha256"] or
            hashlib.sha256(doc["raw_output"].encode()).hexdigest() != doc["output_sha256"]):
        raise ValueError("role inference receipt input/output mismatch")
    if v2 and (doc.get("response_protocol") != PROTOCOL or
               doc.get("evidence_aliases") != aliases(doc["evidence_refs"])):
        raise ValueError("scientific receipt alias mapping differs from canonical material order")
    if doc["status"] == "accepted":
        parsed = parse_for_stage(contract, doc.get("stage_name", ""), doc["role"],
                                 doc["raw_output"], doc["evidence_refs"])
        if parsed.to_dict() != doc["answer"]:
            raise ValueError("role inference receipt decision differs from raw output")
    elif v2:
        if doc["status"] != "rejected" or "answer" in doc:
            raise ValueError("invalid scientific receipt status")
        try:
            parse_for_stage(contract, doc["stage_name"], doc["role"],
                            doc["raw_output"], doc["evidence_refs"])
        except ValueError as error:
            if doc.get("error") != str(error):
                raise ValueError("scientific rejection reason differs from replay") from error
        else:
            raise ValueError("scientific rejected receipt parses successfully")
    return doc
