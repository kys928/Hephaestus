"""Research-only cooperative episode contracts. No production authorization."""
from dataclasses import dataclass, asdict
from hashlib import sha256
import json

ROLES = ("judge", "diagnosis", "planner", "controller", "evaluator")
FAULTS = ("label_noise", "tokenizer_mismatch", "coverage_gap", "learning_rate",
          "undertraining", "context_truncation", "evaluation_leakage", "checkpoint_stale")
TRAIN_FAMILIES = ("sum", "difference", "affine", "conditional")
DEV_FAMILIES = ("product", "xor")
MODES = ("controlled", "adversarial", "open_ended")
TRANSFER_FAMILIES = ("quadratic", "gated_product", "bit_mix")
PROTECTED_SPLITS = ("protected_in_domain", "protected_transfer")
SPLITS = ("train", "development", *PROTECTED_SPLITS)
# Actor-visible probe names are actions, not hidden truth or case identifiers.
PROBES = ("data_audit", "tokenizer_audit", "optimizer_trace", "context_probe",
          "evaluation_audit", "checkpoint_audit", "validation_probe", "subset_probe")
REPAIRS = ("clean_labels", "align_tokenizer", "restore_coverage", "stabilize_lr",
           "increase_dose", "restore_context", "independent_eval", "load_latest")
FAULT_REPAIR = dict(zip(FAULTS, REPAIRS, strict=True))
OBJECTIVE = ("Improve independently measured next-token prediction without "
             "unnecessary interventions; justify causal claims with observations.")
MAX_TURNS = 32
MAX_EXPERIMENTS = 4
MAX_NEW_TOKENS = 384

def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).encode()

def digest(value):
    return "sha256:" + sha256(canonical(value)).hexdigest()

@dataclass(frozen=True, slots=True)
class Scenario:
    """Privileged spec: not serialized into the actor observation."""
    family: str
    seed: int
    faults: tuple[str, ...]
    mode: str
    split: str
    noise_rate: float
    bad_lr: float
    low_dose: int
    width: int
    vocab: int
    def __post_init__(self):
        families={"train":TRAIN_FAMILIES,"development":DEV_FAMILIES,
                  "protected_in_domain":TRAIN_FAMILIES,"protected_transfer":TRANSFER_FAMILIES}
        if self.split not in families or self.family not in families[self.split]:
            raise ValueError("invalid family-disjoint scenario partition")
        if (type(self.seed) is not int or self.seed < 0 or self.mode not in MODES
                or tuple(sorted(set(self.faults))) != self.faults
                or not set(self.faults) <= set(FAULTS) or len(self.faults)>3):
            raise ValueError("invalid scenario identity")
        if not (.15 <= self.noise_rate <= .45 and .3 <= self.bad_lr <= 1.2
                and self.low_dose in (8,12,16) and self.width in (32,48,64)
                and self.vocab in (8,12,16)):
            raise ValueError("scenario exceeds approved sandbox bounds")
    @property
    def identity(self):
        return digest(asdict(self))

@dataclass(frozen=True, slots=True)
class Action:
    """Finite action authority; prose is advisory, never an executable command."""
    option: str
    rationale: str
    evidence_refs: tuple[str,...]
    prediction: str
    @classmethod
    def parse(cls, raw, allowed, visible):
        if not isinstance(raw,dict) or set(raw)!={"option","rationale","evidence_refs","prediction"}:
            raise ValueError("expected exact cooperative action fields")
        option, rationale = raw["option"],raw["rationale"]
        refs,prediction=raw["evidence_refs"],raw["prediction"]
        if (not isinstance(option,str) or option not in allowed
                or not isinstance(rationale,str) or not rationale.strip() or len(rationale)>600
                or not isinstance(refs,list) or len(refs)>3
                or any(not isinstance(ref,str) or ref not in visible for ref in refs)
                or len(refs)!=len(set(refs))
                or prediction not in ("lower","higher","unchanged","inconclusive")
                or (not option.startswith("propose:") and prediction!="inconclusive")):
            raise ValueError("invalid action, evidence citation, prediction or rationale")
        return cls(option,rationale,tuple(refs),prediction)

@dataclass(frozen=True, slots=True)
class PolicyIdentity:
    role: str
    checkpoint_ref: str
    def __post_init__(self):
        if self.role not in ROLES or not isinstance(self.checkpoint_ref,str) or not self.checkpoint_ref.startswith("sha256:") or len(self.checkpoint_ref)!=71 or any(c not in "0123456789abcdef" for c in self.checkpoint_ref[7:]):
            raise ValueError("invalid role checkpoint")
