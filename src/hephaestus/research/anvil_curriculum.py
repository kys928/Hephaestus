"""Competence-adaptive curriculum, population partner sampling and history ingestion."""
from collections import defaultdict,deque
from random import Random
from hephaestus.schemas.anvil_ctde import ROLES

class AdaptiveCurriculum:
    def __init__(self,seed=271828,window=24):
        if not 4<=window<=256:raise ValueError("invalid curriculum window")
        self.rng=Random(seed);self.window=window;self.history=defaultdict(lambda:deque(maxlen=window))
    def record(self,spec,score):
        if spec.split!="train":raise PermissionError("development results cannot drive training curriculum")
        key=(spec.mode,len(spec.faults));self.history[key].append(float(score))
    def choose(self,specs):
        groups=defaultdict(list)
        for s in specs:
            if s.split=="train":groups[(s.mode,len(s.faults))].append(s)
        if not groups:raise ValueError("no train scenarios")
        weights=[]
        for key in groups:
            h=list(self.history[key]);half=len(h)//2
            progress=abs(sum(h[half:])/max(1,len(h)-half)-sum(h[:half])/max(1,half)) if half else .2
            # Nonzero sampling floor prevents forgetting hard and healthy tasks.
            weights.append(.15+progress+1/(1+len(h)))
        key=self.rng.choices(list(groups),weights=weights,k=1)[0]
        return self.rng.choice(groups[key])

class PartnerPopulation:
    def __init__(self,current,archive,seed=271828):
        if set(current)!=set(ROLES) or set(archive)!=set(ROLES):raise ValueError("five role population required")
        self.current=current;self.archive=archive;self.rng=Random(seed)
        for role in ROLES:
            if any(p.identity.role!=role for p in (current[role],*archive[role])):
                raise ValueError("partner role mismatch")
    def team(self,anchor=None,archive_probability=.3):
        if anchor is not None and anchor not in ROLES:raise ValueError("unknown trainable role")
        if not 0<=archive_probability<=1:raise ValueError("invalid population probability")
        return {role:(self.rng.choice(self.archive[role]) if role!=anchor and self.archive[role]
                      and self.rng.random()<archive_probability else self.current[role])
                for role in ROLES}

def historical_case(artifacts,refs):
    """Re-open actual historical evidence. Not an executable counterfactual
    unless the original target/optimizer/data/RNG and intervention authority
    are separately reconstructed. Never fabricate missing outcomes."""
    from hephaestus.storage.verified import read_verified_json
    if not refs or len(set(refs))!=len(refs):raise ValueError("unique historical evidence required")
    return {"schema":"anvil.historical-case.v1","evidence":[{"ref":r,"document":read_verified_json(artifacts,r)} for r in refs],
            "counterfactual_executable":False,"eligible_for_online_reward":False}
