"""Bounded real CPU neural next-token lab (NumPy, no external data/network).

Two-context-token MLP, categorical cross entropy, Adam updates. Faults mutate
actual data, representation, optimizer, evaluation or checkpoint selection.
All interventions have a fixed optimizer-step allocation and isolated state.
Not a proxy for large-language-model scientific performance.
"""
from copy import deepcopy
from dataclasses import asdict
import numpy as np
from hephaestus.schemas.anvil_ctde import Scenario, FAULT_REPAIR, REPAIRS, PROBES, digest

INITIAL_STEPS=128
INTERVENTION_STEPS=48
BATCH=64
N_TRAIN=768
N_EVAL=256

def _targets(family,a,b,v):
    if family=="sum": return (a+b)%v
    if family=="difference": return (a-b)%v
    if family=="affine": return (3*a+5*b+1)%v
    if family=="conditional": return np.where(a%2==0,(a+b)%v,(a-b)%v)
    if family=="product": return (a*b+a+1)%v
    if family=="xor": return (a^b)%v
    raise ValueError("unknown synthetic task")

def _hash_array(x):
    from hashlib import sha256
    return sha256(x.tobytes()).hexdigest()

def _rows(rng,n,v,family,coverage=False):
    a=rng.integers(0,v//2 if coverage else v,n)
    b=rng.integers(0,v,n)
    return np.column_stack((a,b,_targets(family,a,b,v))).astype(np.int64)

class NeuralSandbox:
    def __init__(self,spec:Scenario):
        self.spec=spec
        self.faults=set(spec.faults)
        self.rng=np.random.default_rng(spec.seed)
        # Disjoint generated example identities; identical token contexts may
        # recur (finite synthetic vocabulary). Never claim lexical disjointness.
        self.clean_train=_rows(self.rng,N_TRAIN,spec.vocab,spec.family)
        self.gap_train=_rows(self.rng,N_TRAIN,spec.vocab,spec.family,True)
        self.validation=_rows(self.rng,N_EVAL,spec.vocab,spec.family)
        self.critic_test=_rows(self.rng,N_EVAL,spec.vocab,spec.family)
        self.noise_mask=self.rng.random(N_TRAIN)<spec.noise_rate
        self.noise_shift=self.rng.integers(1,spec.vocab,N_TRAIN)
        v,h=spec.vocab,spec.width
        self.weights=[self.rng.normal(0,.15,(2*v,h)),np.zeros(h),
                      self.rng.normal(0,.15,(h,v)),np.zeros(v)]
        self.initial_weights=deepcopy(self.weights)
        self.m=[np.zeros_like(w) for w in self.weights]
        self.u=[np.zeros_like(w) for w in self.weights]
        self.steps=0
        self.experiments=0
        self.last_grad=0.
        self.train_loss=0.
        self._train(spec.low_dose if "undertraining" in self.faults else INITIAL_STEPS)
        self.baseline=self.metrics()
    def clone(self):
        return deepcopy(self)
    def state(self):
        return {"spec":asdict(self.spec),"faults":sorted(self.faults),
                "weights":[w.tolist() for w in self.weights],
                "initial_weights":[w.tolist() for w in self.initial_weights],
                "m":[w.tolist() for w in self.m],"u":[w.tolist() for w in self.u],
                "rng":deepcopy(self.rng.bit_generator.state),"steps":self.steps,
                "experiments":self.experiments,"last_grad":self.last_grad,
                "train_loss":self.train_loss,"baseline":self.baseline}
    def state_ref(self):
        return digest(self.state())
    @classmethod
    def restore(cls,state):
        spec=dict(state["spec"]);spec["faults"]=tuple(spec["faults"])
        obj=cls(Scenario(**spec))
        obj.faults=set(state["faults"])
        for name in ("weights","initial_weights","m","u"):
            setattr(obj,name,[np.asarray(w,dtype=np.float64) for w in state[name]])
        obj.rng.bit_generator.state=deepcopy(state["rng"])
        for name in ("steps","experiments","last_grad","train_loss","baseline"):
            setattr(obj,name,deepcopy(state[name]))
        if obj.state_ref()!=digest(state):
            raise ValueError("sandbox state restore differs")
        return obj
    def train_rows(self):
        rows=(self.gap_train if "coverage_gap" in self.faults else self.clean_train).copy()
        if "label_noise" in self.faults:
            rows[self.noise_mask,2]=(rows[self.noise_mask,2]+self.noise_shift[self.noise_mask])%self.spec.vocab
        if "tokenizer_mismatch" in self.faults:
            rows[:,2]=(rows[:,2]+1)%self.spec.vocab
        return rows
    def _forward(self,rows,weights,truncate=False):
        v=self.spec.vocab
        x=np.zeros((len(rows),2*v))
        x[np.arange(len(rows)),0 if truncate else rows[:,0]]=1
        x[np.arange(len(rows)),v+rows[:,1]]=1
        h=np.tanh(x@weights[0]+weights[1])
        logits=h@weights[2]+weights[3]
        logits-=logits.max(axis=1,keepdims=True)
        logp=logits-np.log(np.exp(logits).sum(axis=1,keepdims=True))
        return x,h,logp
    def _loss(self,rows,weights,truncate):
        _,_,lp=self._forward(rows,weights,truncate)
        return float(-lp[np.arange(len(rows)),rows[:,2]].mean()),float((lp.argmax(1)==rows[:,2]).mean())
    def _train(self,steps):
        rows=self.train_rows()
        lr=self.spec.bad_lr if "learning_rate" in self.faults else .035
        for _ in range(steps):
            batch=rows[self.rng.integers(0,len(rows),BATCH)]
            x,h,lp=self._forward(batch,self.weights,"context_truncation" in self.faults)
            self.train_loss=float(-lp[np.arange(BATCH),batch[:,2]].mean())
            d=np.exp(lp);d[np.arange(BATCH),batch[:,2]]-=1;d/=BATCH
            z=(d@self.weights[2].T)*(1-h*h)
            g=[x.T@z,z.sum(0),h.T@d,d.sum(0)]
            self.last_grad=float(np.sqrt(sum(float((q*q).sum()) for q in g)))
            self.steps+=1
            for i,grad in enumerate(g):
                self.m[i]=.9*self.m[i]+.1*grad
                self.u[i]=.999*self.u[i]+.001*grad*grad
                self.weights[i]-=lr*(self.m[i]/(1-.9**self.steps))/(np.sqrt(self.u[i]/(1-.999**self.steps))+1e-8)
            if not all(np.isfinite(w).all() for w in self.weights):
                raise FloatingPointError("nonfinite bounded lab optimizer")
    def metrics(self):
        # Independent outcome always uses untouched validation rows and latest
        # weights, but the currently deployed context representation.
        truncate="context_truncation" in self.faults
        clean_loss,clean_acc=self._loss(self.critic_test,self.weights,truncate)
        displayed_rows=self.train_rows()[:N_EVAL] if "evaluation_leakage" in self.faults else self.validation
        displayed_weights=self.initial_weights if "checkpoint_stale" in self.faults else self.weights
        shown_loss,shown_acc=self._loss(displayed_rows,displayed_weights,truncate)
        return {"independent_nll":clean_loss,"independent_accuracy":clean_acc,
                "reported_nll":shown_loss,"reported_accuracy":shown_acc,
                "train_last_nll":self.train_loss,"steps":self.steps}
    def observe(self,probe):
        if probe not in PROBES: raise ValueError("unknown probe")
        rows=self.train_rows(); m=self.metrics()
        if probe=="data_audit":
            clean=_targets(self.spec.family,rows[:,0],rows[:,1],self.spec.vocab)
            # Audit only a bounded sample, not the hidden corruption flag.
            result={"sampled_label_disagreement":float((clean[:32]!=rows[:32,2]).mean()),
                    "first_token_coverage":len(set(rows[:,0]))/self.spec.vocab,
                    "row_count":len(rows),"unique_context_fraction":len(set(map(tuple,rows[:,:2])))/len(rows)}
        elif probe=="tokenizer_audit":
            expected=np.arange(self.spec.vocab,dtype=np.int64)
            actual=(expected+1)%self.spec.vocab if "tokenizer_mismatch" in self.faults else expected
            result={"training_target_mapping_sha256":_hash_array(actual),
                    "evaluation_target_mapping_sha256":_hash_array(expected),
                    "roundtrip_sample_agreement":float((expected==actual).mean())}
        elif probe=="optimizer_trace":
            result={"completed_updates":self.steps,"last_grad_norm":self.last_grad,
                    "last_train_nll":self.train_loss,
                    "optimizer_lr":self.spec.bad_lr if "learning_rate" in self.faults else .035}
        elif probe=="context_probe":
            sample=self.validation[:32].copy()
            changed=sample.copy();changed[:,0]=(changed[:,0]+1)%self.spec.vocab
            lp=self._forward(sample,self.weights,"context_truncation" in self.faults)[2]
            lp2=self._forward(changed,self.weights,"context_truncation" in self.faults)[2]
            result={"context_sensitivity":float(np.abs(lp-lp2).mean()),"configured_context_tokens":1 if "context_truncation" in self.faults else 2}
        elif probe=="evaluation_audit":
            # Row identity overlap (not token-context overlap).
            result={"reported_nll":m["reported_nll"],"reported_accuracy":m["reported_accuracy"],
                    "evaluation_rows":N_EVAL,"row_identity_overlap":N_EVAL if "evaluation_leakage" in self.faults else 0}
        elif probe=="validation_probe":
            nll,acc=self._loss(self.validation,self.weights,"context_truncation" in self.faults)
            result={"validation_nll":nll,"validation_accuracy":acc,"evaluation_rows":N_EVAL,
                    "row_identity_overlap":0}
        elif probe=="subset_probe":
            # Genuine small-sample measurements, adversarially selected for
            # extremes in adversarial mode. No invented measurements.
            sample=self.validation
            _,_,lp=self._forward(sample,self.weights,"context_truncation" in self.faults)
            nll=-lp[np.arange(len(sample)),sample[:,2]]
            if self.spec.mode=="adversarial":
                order=np.argsort(nll)
                idx=order[:8] if self.spec.seed%2==0 else order[-8:]
            else:
                idx=np.random.default_rng(self.spec.seed+1).choice(len(sample),8,replace=False)
            result={"subset_nll":float(nll[idx].mean()),"subset_accuracy":float((lp[idx].argmax(1)==sample[idx,2]).mean()),
                    "sample_count":len(idx),"parent_count":len(sample),"selection_provenance":"not independently audited"}
        else:
            result={"latest_weight_digest":digest([w.tolist() for w in self.weights]),
                    "evaluated_weight_digest":digest([w.tolist() for w in (self.initial_weights if "checkpoint_stale" in self.faults else self.weights)]),
                    "updates_recorded":self.steps}
        return result
    def intervene(self,repair,*,dose=INTERVENTION_STEPS):
        if repair not in (*REPAIRS,"matched_continue") or dose not in (0,INTERVENTION_STEPS):
            raise ValueError("unapproved sandbox intervention or dose")
        if dose==0 and repair not in ("independent_eval","load_latest","matched_continue"):
            raise ValueError("weight-changing interventions require an optimizer dose")
        # Every experiment performs exactly the same number of real updates;
        # increase_dose changes the continuation diagnosis, not the comparison dose.
        before=self.metrics(); before_ref=self.state_ref()
        removed=[f for f,r in FAULT_REPAIR.items() if r==repair and f in self.faults and f!="undertraining"]
        self.faults.difference_update(removed)
        self._train(dose)
        if self.steps>=INITIAL_STEPS:
            self.faults.discard("undertraining")
        self.experiments+=1
        return {"intervention":repair,"before":before,"after":self.metrics(),
                "before_ref":before_ref,"after_ref":self.state_ref(),
                "optimizer_updates":dose}
