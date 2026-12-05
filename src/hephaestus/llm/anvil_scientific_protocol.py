"""New scientific prompt/response protocol; original role contract remains frozen.

Short aliases are prompt-local labels, never evidence authority. Canonical
references are reconstructed from the signed prepared task and retained separately
from raw model output. A structurally valid measurement is not a scientific pass.
"""
from dataclasses import dataclass, replace
import json

from hephaestus.llm.role_contract import KEYS, RoleAnswer, RoleEvidence
from hephaestus.schemas.anvil_scientific import (
    STAGE, PROTOCOL, RECEIPT_SCHEMA, SCIENTIFIC_STAGES, CONSTRAINED_STAGE,
    CONSTRAINED_RECEIPT_SCHEMA, DECODING_POLICY, aliases,
)

SCIENCE_KEYS = frozenset({"procedure", "metric", "coverage_prediction",
                         "retrieval_prediction", "inconclusive_if", "peer_response"})
ALLOWED_ACTIONS = {"diagnosis": {"collect_more_evidence", "request_recheck"},
                   "planner": {"request_recheck"}}
PLANNER_DECISIONS = {"collect_more_evidence", "stop_experiment"}


@dataclass(frozen=True, slots=True)
class ScientificRoleAnswer(RoleAnswer):
    science: dict

    def to_dict(self):
        return dict(RoleAnswer.to_dict(self), science=self.science)


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate scientific response key")
        result[key] = value
    return result


def _text(value, maximum):
    return isinstance(value, str) and bool(value.strip()) and len(value) <= maximum


def render(contract, task):
    if task.role not in ALLOWED_ACTIONS or task.stage_name not in SCIENTIFIC_STAGES:
        raise ValueError("scientific protocol is scoped to the two specialists")
    refs = [row.ref for row in task.evidence]
    mapping = aliases(refs)
    # Reuse the certified role vocabulary, not its frozen response protocol.
    alias_task = replace(task, stage_name="anvil_rehearsal",
                         evidence=tuple(RoleEvidence(alias, row.fact)
                           for alias, row in zip(mapping, task.evidence)))
    base = contract.prompt(alias_task)
    base = base.replace("exactly these keys: " + ", ".join(KEYS) + ".",
                        "exactly these keys: " + ", ".join(KEYS) + ", science.")
    observation_labels = " or ".join(list(mapping)[1:])
    base = base.replace("cite only material evidence from this case",
                        "cite exact visible E-labels only, including at least one observation (" + observation_labels + "); never copy hashes")
    vocab = contract.profile(task.role)["vocabulary"]
    base = base.replace("- action: " + ", ".join(vocab["action"]),
                        "- action: " + ", ".join(sorted(ALLOWED_ACTIONS[task.role])))
    if task.role == "planner":
        base = base.replace("- decision: " + ", ".join(vocab["decision"]),
                            "- decision: " + ", ".join(sorted(PLANNER_DECISIONS)))
    peer = ("peer_response must be null; there is no prior contribution."
            if len(refs) == 2 else
            f'peer_response must be an object with exactly target ("{"P2" if task.role == "diagnosis" else "P1"}"), '
            'stance ("revise", "retain", or "challenge"), and reason (name a specific earlier proposal and explain your response).')
    return base + (
        "\n\nSCIENTIFIC RESPONSE PROTOCOL " + PROTOCOL + ":\n"
        "Evaluation only. No dataset, model, training, indexing or retrieval mutation. "
        "Choose an observation or read-only test, not a repair. "
        "Allowed actions: " + ", ".join(sorted(ALLOWED_ACTIONS[task.role])) + ".\n"
        "H1: incomplete source coverage. H2: inconsistent runtime retrieval, replay or indexing. "
        "Neither is established. They may coexist. Propose ONE discriminating measurement; "
        "describe population, comparison/control, metric (including denominator), distinct predicted outcomes "
        "under H1 and H2, and when the result would remain inconclusive. Do not invent measured results.\n"
        "science must be an object with exactly procedure, metric, coverage_prediction, "
        "retrieval_prediction, inconclusive_if, peer_response. "
        "Each of the first five values is a short nonempty string (max 240 characters). "
        "If unable to design a measurement, state the limitation explicitly rather than fabricate one. "
        + peer + " Use a concise rationale (max 400 characters), at most three uncertainties (120 characters each). "
        "Cite only the visible material aliases; P-labels identify peer claims, not factual evidence."
    )


def parse(contract, role, raw, refs, *, project_reasoning=True):
    if role not in ALLOWED_ACTIONS:
        raise ValueError("scientific protocol role not supported")
    mapping = aliases(refs)
    projected = raw.strip()
    for stop in (contract.profile(role).get("reasoning_projection", []) if project_reasoning else []):
        if stop in projected:
            projected = projected.rsplit(stop, 1)[-1].strip()
    try:
        data = json.loads(projected, object_pairs_hook=_unique_pairs)
    except (TypeError, json.JSONDecodeError) as error:
        raise ValueError("scientific response must be one complete JSON object") from error
    if not isinstance(data, dict) or set(data) != set(KEYS) | {"science"}:
        raise ValueError("scientific response must have the exact versioned keys")
    science = data["science"]
    if not isinstance(science, dict) or set(science) != SCIENCE_KEYS:
        raise ValueError("scientific measurement fields differ")
    if any(not _text(science[k], 240) for k in SCIENCE_KEYS - {"peer_response"}):
        raise ValueError("scientific measurement fields must be bounded and nonempty")
    peer = science["peer_response"]
    if len(refs) == 2:
        if peer is not None:
            raise ValueError("round one cannot claim a peer response")
    elif (not isinstance(peer, dict) or set(peer) != {"target", "stance", "reason"}
          or peer["target"] != ("P2" if role == "diagnosis" else "P1")
          or peer["stance"] not in ("revise", "retain", "challenge")
          or not _text(peer["reason"], 400)):
        raise ValueError("round two requires a bounded response to the actual other specialist")
    labels = data["evidence_refs"]
    if (not isinstance(labels, list) or not labels
            or any(not isinstance(label, str) or label not in mapping for label in labels)
            or len(set(labels)) != len(labels)
            or not any(label != "E1" for label in labels)):
        raise ValueError("scientific response must cite distinct visible observation aliases")
    if not isinstance(data["action"], str) or data["action"] not in ALLOWED_ACTIONS[role]:
        raise ValueError("scientific response proposes an action outside evaluation-only scope")
    if role == "planner" and (not isinstance(data["decision"], str) or data["decision"] not in PLANNER_DECISIONS):
        raise ValueError("scientific planner decision is outside evaluation-only scope")
    if (not _text(data["rationale"], 400) or not isinstance(data["uncertainties"], list)
            or len(data["uncertainties"]) > 3
            or any(not _text(item, 120) for item in data["uncertainties"])):
        raise ValueError("scientific rationale or uncertainty exceeds the protocol")
    # Translate exact labels only. No guessing, prefix repair or raw-output edits.
    v1 = {key: data[key] for key in KEYS}
    v1["evidence_refs"] = [mapping[label] for label in labels]
    answer = contract.parse(role, json.dumps(v1, ensure_ascii=False), set(refs),
                            project_reasoning=project_reasoning)
    return ScientificRoleAnswer(answer.decision, answer.action, answer.primary_variable,
                                answer.confidence, answer.evidence_refs, answer.uncertainties,
                                answer.rationale, science)


def parse_for_stage(contract, stage, role, raw, refs):
    if stage in SCIENTIFIC_STAGES:
        return parse(contract, role, raw, refs, project_reasoning=stage == STAGE)
    return contract.parse(role, raw, set(refs))


def receipt_fields(task):
    if task.stage_name in SCIENTIFIC_STAGES:
        result = {"schema": RECEIPT_SCHEMA, "response_protocol": PROTOCOL,
                  "evidence_aliases": aliases([row.ref for row in task.evidence])}
        if task.stage_name == CONSTRAINED_STAGE:
            result.update(schema=CONSTRAINED_RECEIPT_SCHEMA, decoding_policy=DECODING_POLICY)
        return result
    return {"schema": "role-inference.v1"}
