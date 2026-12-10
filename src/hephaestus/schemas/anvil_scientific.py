"""Explicit opt-in protocol identity for the second Anvil investigation."""
from hephaestus.schemas.anvil import require_digest

PROTOCOL = "anvil.evidence-reference.v2"
STAGE = "anvil_scientific_v2"
INVESTIGATION = "diagnosis-planner-v2"
RECEIPT_SCHEMA = "role-inference.v2"
CONSTRAINED_STAGE = "anvil_scientific_constrained_v3"
CONSTRAINED_INVESTIGATION = "diagnosis-planner-constrained-v3"
CONSTRAINED_RECEIPT_SCHEMA = "role-inference.v3"
DECODING_POLICY = "anvil.json-grammar.v1"
SCIENTIFIC_STAGES = frozenset({STAGE, CONSTRAINED_STAGE})


def uses_constrained(plan):
    if plan.get("schema") != "anvil.dispatch.v3":
        if "decoding_policy" in plan or plan.get("investigation") == CONSTRAINED_INVESTIGATION:
            raise ValueError("constrained decoding requires the separate versioned plan")
        return False
    if (plan.get("response_protocol") != PROTOCOL or plan.get("decoding_policy") != DECODING_POLICY
            or plan.get("investigation") != CONSTRAINED_INVESTIGATION):
        raise ValueError("unknown constrained Anvil dispatch protocol")
    return True


def uses_v2(plan):
    """Whether the plan uses scientific response fields (v2 or constrained v3)."""
    if uses_constrained(plan):
        return True
    schema = plan.get("schema")
    if schema == "anvil.dispatch.v1":
        if "response_protocol" in plan or plan.get("investigation") == INVESTIGATION:
            raise ValueError("v1 cannot select the scientific response protocol")
        return False
    if (schema != "anvil.dispatch.v2" or plan.get("response_protocol") != PROTOCOL
            or plan.get("investigation") != INVESTIGATION):
        raise ValueError("unknown Anvil dispatch protocol")
    return True


def aliases(refs):
    """Plan order is authoritative and append-only across rounds."""
    if len(refs) not in (2, 3) or len(set(refs)) != len(refs):
        raise ValueError("scientific context requires two or three distinct material references")
    for ref in refs:
        require_digest(ref)
    return {f"E{i}": ref for i, ref in enumerate(refs, 1)}
