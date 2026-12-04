"""Synchronous cooperative learning over a fixed population per optimization batch.

Local/private composition only. An explicit trusted operator supplies authority,
verified actors and teachers, original training replay, and private storage.
No GPU provisioning or automatic production dispatch is included.
"""
from dataclasses import dataclass,asdict
from hashlib import sha256
from statistics import mean
from hephaestus.schemas.anvil_ctde import ROLES,digest
from hephaestus.training.anvil_sandbox import NeuralSandbox
from hephaestus.control.anvil_cooperative import CooperativeEpisode
from hephaestus.training.anvil_ctde import rollout,counterfactual_advantages,optimize_role,verify_rollout
from hephaestus.training.anvil_ctde_checkpoint import save_role_checkpoint

@dataclass(frozen=True,slots=True)
class CTDEPlan:
    campaign_id:str
    seed:int=271828
    epochs:int=1
    episodes_per_role:int=4
    alternatives:int=3
    replay_batch:int=4
    token_budget:int=8192
    turn_budget:int=32
    experiment_budget:int=4
    archive_probability:float=.3
    critic_mix:float=.25
    def __post_init__(self):
        if (not self.campaign_id or len(self.campaign_id)>96
                or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for c in self.campaign_id)
                or not 1<=self.epochs<=1000 or not 1<=self.episodes_per_role<=128
                or not 1<=self.alternatives<=8 or not 1<=self.replay_batch<=32
                or not 1<=self.turn_budget<=32 or not 1<=self.token_budget<=12288
                or not 0<=self.experiment_budget<=4 or not 0<=self.archive_probability<=1
                or not 0<=self.critic_mix<1):
            raise ValueError("invalid CTDE campaign bounds")
    @property
    def ref(self):return digest(asdict(self))

class CTDECampaign:
    def __init__(self,plan,*,population,optimizers,critic,curriculum,role_replay,journal,
                 checkpoint_root,authorize,checkpoint_writer=save_role_checkpoint,archive_loader=None):
        if set(optimizers)!=set(ROLES) or set(role_replay)!=set(ROLES):
            raise ValueError("all five independent role optimizers and replay sources required")
        self.plan=plan;self.population=population;self.optimizers=optimizers;self.critic=critic
        self.curriculum=curriculum;self.role_replay=role_replay;self.journal=journal
        self.root=checkpoint_root;self.authorize=authorize;self.checkpoint_writer=checkpoint_writer
        self.archive_loader=archive_loader
    def _check(self,phase):
        # The injected authorizer is an existing trusted operator boundary,
        # not a model approval or permission inferred from reward.
        if self.authorize(self.plan.ref,phase) is not True:
            raise PermissionError("CTDE campaign is not authorized")
    def _retain(self,epoch,document):
        return self.journal.retain(f"{self.plan.campaign_id}-{epoch}",document)
    def collect_epoch(self,epoch,specs,start):
        credit={r:[] for r in ROLES};traces=[];trace_refs=[];credit_refs=[]
        for anchor in ROLES:
            for i in range(self.plan.episodes_per_role):
                self._check("rollout")
                spec=self.curriculum.choose(specs)
                team=self.population.team(anchor=anchor,archive_probability=self.plan.archive_probability)
                seed=int(sha256(f"{self.plan.seed}:{epoch}:{anchor}:{i}".encode()).hexdigest()[:15],16)
                ep=CooperativeEpisode(NeuralSandbox(spec),token_budget=self.plan.token_budget,
                    turn_budget=self.plan.turn_budget,experiment_budget=self.plan.experiment_budget)
                trace=rollout(ep,team,seed)
                verify_rollout(trace)
                ref=self._retain(epoch,trace.document())
                alternatives=counterfactual_advantages(trace,team,samples=self.plan.alternatives,
                   max_branches=self.plan.turn_budget*self.plan.alternatives,anchor=anchor,
                   retain_branch=lambda doc:self._retain(epoch,doc))
                for c in alternatives:
                    t=trace.transitions[c["transition"]]
                    # Previously fitted V(h) is independent of this action.
                    v=self.critic.predict(t.global_features)
                    advantage=(1-self.plan.critic_mix)*c["advantage"]+self.plan.critic_mix*(trace.score["reward"]-v)
                    credit[anchor].append((t,advantage))
                credit_refs.append(self._retain(epoch,{"schema":"anvil.ctde-credit.v1","trajectory_ref":ref,
                    "anchor":anchor,"alternatives":alternatives}))
                traces.append(trace);trace_refs.append(ref)
                self.curriculum.record(spec,trace.score["reward"])
        # Collect all roles before changing any actor. Missing exposure
        # means no honest update can be claimed for that role.
        if any(not credit[r] for r in ROLES):
            raise RuntimeError("population rollout lacked one or more specialist roles; no actor updates")
        if start!={r:self.population.current[r].identity.checkpoint_ref for r in ROLES}:
            raise PermissionError("actors changed during synchronous collection")
        return credit,traces,trace_refs,credit_refs

    def run(self,specs):
        specs=list(specs)
        if not specs or any(s.split!="train" for s in specs):
            raise PermissionError("training campaign may consume only train scenarios")
        if self.archive_loader is None and self.plan.epochs>1:
            raise PermissionError("multi-epoch population training requires immutable checkpoint reload")
        results=[]
        for epoch in range(self.plan.epochs):
            self._check("rollout")
            start={r:self.population.current[r].identity.checkpoint_ref for r in ROLES}
            start_ref=self._retain(epoch,{"schema":"anvil.ctde-epoch-intent.v1","plan_ref":self.plan.ref,
                    "epoch":epoch,"policies":start})
            self.journal.begin_epoch(self.plan.campaign_id,epoch,self.plan.ref,start_ref)
            credit,traces,trace_refs,credit_refs=self.collect_epoch(epoch,specs,start)
            self._check("critic_update")
            value_loss=self.critic.fit(traces)
            updated={}
            for role in ROLES:
                self._check("actor_update:"+role)
                actor=self.population.current[role]
                replay=self.role_replay[role]
                rows=replay.sample(self.plan.replay_batch,self.plan.seed+epoch)
                receipt=optimize_role(actor,self.optimizers[role],credit[role],rows,replay_admission=replay.admits)
                receipt["role_replay_manifest_ref"]=replay.manifest_ref
                checkpoint=self.checkpoint_writer(self.root,actor,self.optimizers[role],receipt)
                if checkpoint["policy_ref"]!=actor.identity.checkpoint_ref or checkpoint["policy_ref"]==start[role]:
                    raise RuntimeError("updated role lacks a distinct verified checkpoint")
                ref=self._retain(epoch,{"schema":"anvil.ctde-role-update.v1","receipt":receipt,
                       "checkpoint":checkpoint})
                updated[role]={"policy_ref":checkpoint["policy_ref"],"receipt_ref":ref}
                if self.archive_loader is not None:
                    archived=self.archive_loader(role,checkpoint)
                    if archived is actor or archived.identity.checkpoint_ref!=checkpoint["policy_ref"]:
                        raise ValueError("archive must be an independent immutable actor")
                    if any(p.requires_grad for p in archived.model.parameters()):
                        raise PermissionError("archive policy must be frozen")
                    self.population.archive[role].append(archived)
            result={"schema":"anvil.ctde-epoch-result.v1","epoch":epoch,"intent_ref":start_ref,
                     "trajectory_refs":trace_refs,"credit_refs":credit_refs,"roles":updated,
                     "critic_loss":value_loss,"mean_train_reward":mean(t.score["reward"] for t in traces),
                     "actual_actor_optimizer_updates":len(updated),"production_promotion_authorized":False}
            result["result_ref"]=self._retain(epoch,result)
            results.append(result)
        return results
