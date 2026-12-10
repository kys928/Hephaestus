"""Bounded, non-authoritative RunPod HTTP rejection diagnostics.

Never retain response text, arbitrary error codes, headers, request values or
hashes of potentially secret-bearing response bodies. Provider text is
untrusted; only fixed local labels can leave this classifier. Labels are hints,
not proof of allocation rejection, authorization, or absence.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import re

MAX_ERROR_BYTES = 16384
_MAX_MESSAGES = 16
_MAX_MESSAGE_CHARS = 2048

# Local vocabulary, not a claim about a provider's undocumented error taxonomy.
_PATTERNS = {
    "capacity_hint": r"\b(?:no (?:available |suitable )?(?:gpus?|machines?|capacity)|(?:insufficient|unavailable) (?:gpu |compute )?capacity|out of (?:stock|capacity)|(?:gpus?|machines?) (?:are )?(?:not available|unavailable)|(?:no|not enough) (?:resources|hosts) (?:available|found)|not enough (?:available )?gpus?)\b",
    "validation_hint": r"\b(?:validation (?:failed|error)|invalid (?:request|parameter|field|value|gpu|image|mount|disk|command|datacenter|environment)|malformed request|required field|missing required|must be (?:a|an|at least|less than)|(?:too long|maximum length|length limit)|unsupported (?:field|parameter|value|gpu|image|mount|region))\b",
    "funding_hint": r"\b(?:insufficient (?:funds|balance|credit|credits)|payment required|billing (?:error|limit)|credit balance (?:too low|insufficient))\b",
    "authorization_hint": r"\b(?:unauthorized|forbidden|permission denied|invalid api key|access denied|authentication failed)\b",
    "rate_limit_hint": r"\b(?:rate limit(?:ed| exceeded)?|too many requests|quota exceeded|request limit exceeded)\b",
    "image_hint": r"\b(?:image (?:not found|does not exist|pull failed)|failed to pull (?:the )?image|invalid image|registry (?:authentication|unauthorized|unavailable))\b",
    "storage_hint": r"\b(?:volume (?:not found|does not exist|unavailable)|invalid (?:volume|mount)|mount (?:failed|not supported)|insufficient disk space)\b",
    "region_hint": r"\b(?:invalid (?:datacenter|region)|(?:datacenter|region) (?:not found|not supported|unavailable)|unsupported (?:datacenter|region))\b",
}
_FIELDS = {
    "gpu": r"\bgpu(?:\.id|\.count)?\b",
    "datacenter": r"\b(?:dataCenterIds?|datacenter|region)\b",
    "image": r"\b(?:image|imageName)\b",
    "disk": r"\b(?:disk|containerDiskInGb)\b",
    "mounts": r"\b(?:mounts?|volumeId|networkVolumeId)\b",
    "command": r"\b(?:cmd|command|entrypoint|dockerStartCmd)\b",
    "environment": r"\b(?:env|environment)\b",
    "ports": r"\bports?\b",
    "name": r"\bname\b",
}

@dataclass(frozen=True, slots=True)
class RejectionDiagnostic:
    body_kind: str
    hints: tuple[str, ...] = ()
    fields: tuple[str, ...] = ()

    def __post_init__(self):
        if self.body_kind not in {"empty", "json", "text", "oversize", "unreadable"}:
            raise ValueError("invalid diagnostic body kind")
        if not set(self.hints) <= set(_PATTERNS) or not set(self.fields) <= set(_FIELDS):
            raise ValueError("unknown diagnostic label")
        if self.fields and "validation_hint" not in self.hints:
            raise ValueError("field hints require validation indication")

    def as_dict(self):
        return {"schema": "runpod.rejection-hints.v1", "body_kind": self.body_kind,
                "hints": list(self.hints), "fields": list(self.fields),
                "authoritative": False}

def _messages(doc):
    # Only conventional error-message fields, no recursive traversal of
    # arbitrary echoed request/credential objects or unknown property names.
    if not isinstance(doc, dict):
        return []
    out = []
    def add(obj):
        if isinstance(obj, str):
            out.append(obj[:_MAX_MESSAGE_CHARS])
        elif isinstance(obj, dict):
            for key in ("title", "detail", "message", "msg", "error"):
                if isinstance(obj.get(key), str):
                    out.append(obj[key][:_MAX_MESSAGE_CHARS])
    add(doc)
    add(doc.get("error"))
    errors = doc.get("errors")
    if isinstance(errors, list):
        for row in errors[:_MAX_MESSAGES]:
            add(row)
    return out[:_MAX_MESSAGES]

def classify_error_bytes(raw: bytes) -> RejectionDiagnostic:
    if len(raw) > MAX_ERROR_BYTES:
        return RejectionDiagnostic("oversize")
    if not raw:
        return RejectionDiagnostic("empty")
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeError:
        return RejectionDiagnostic("unreadable")
    try:
        doc = json.loads(text)
    except (ValueError, RecursionError):
        # HTML/proxy pages and plain text are classified as text, but only
        # short plain messages (not HTML or malformed JSON) produce hints.
        kind = "text"
        messages = [] if text.lstrip().startswith(("<", "{", "[")) else [text[:_MAX_MESSAGE_CHARS]]
    else:
        kind = "json"
        messages = _messages(doc)
    hints = tuple(k for k, p in _PATTERNS.items()
                  if any(re.search(p, m, re.IGNORECASE) for m in messages))
    fields = tuple(k for k, p in _FIELDS.items()
                   if "validation_hint" in hints and any(re.search(p, m, re.IGNORECASE) for m in messages))
    return RejectionDiagnostic(kind, hints, fields)

def read_http_error(error) -> RejectionDiagnostic:
    """Read at most the fixed cap + one sentinel byte; never log the body."""
    try:
        raw = error.read(MAX_ERROR_BYTES + 1)
        if not isinstance(raw, bytes):
            return RejectionDiagnostic("unreadable")
        return classify_error_bytes(raw)
    except Exception:
        return RejectionDiagnostic("unreadable")
    finally:
        try:
            error.close()
        except Exception:
            pass
