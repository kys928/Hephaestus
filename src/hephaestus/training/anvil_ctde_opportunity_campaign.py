"""Isolated sequential training variant; original natural-rollout campaign unchanged."""
from hashlib import sha256
from hephaestus.schemas.anvil_ctde import ROLES
from hephaestus.training.anvil_ctde_sequential_campaign import SequentialCTDECampaign
from hephaestus.research.anvil_role_opportunity import collect_opportunity,OPPORTUNITY_REF

class OpportunitySequentialCampaign(SequentialCTDECampaign):
    def __init__(self,*args,opportunity_protocol_ref,report_opportunity=lambda **_:None,**kwargs):
        if opportunity_protocol_ref!=OPPORTUNITY_REF:
            raise PermissionError("opportunity protocol differs")
        super().__init__(*args,**kwargs)
        if self.plan.episodes_per_role!=1 or self.plan.epochs!=1:
            raise PermissionError("one fixed opportunity per anchor and one round only")
        self.report_opportunity=report_opportunity
        self.opportunity_protocol_ref=opportunity_protocol_ref

    def collect_epoch(self,epoch,specs,start):
        credit={r:[] for r in ROLES};traces=[];trace_refs=[];credit_refs=[]
        for anchor in ROLES:
            self._check("rollout")
            spec=self.curriculum.choose(specs)
            team=self.population.team(anchor=anchor,archive_probability=self.plan.archive_probability)
            seed=int(sha256(f"{self.plan.seed}:{epoch}:{anchor}:0".encode()).hexdigest()[:15],16)
            def on_trace(trace,prefix):
                # Retain exact original decisions before any counterfactual replay.
                # Failure telemetry is bounded and excludes observations or hidden labels.
                ref=self._retain(epoch,trace.document())
                trace_refs.append(ref)
                self.report_opportunity(anchor=anchor,phase="trace",
                    decisions=sum(t.role==anchor for t in trace.transitions),credit=0,
                    termination=trace.score["termination"],scripted_steps=len(prefix["scripted_actions"]),
                    scripted_experiments=prefix["target_experiments"])
            trace,alternatives,prefix=collect_opportunity(spec,anchor,team,seed,
                alternatives=self.plan.alternatives,token_budget=self.plan.token_budget,
                turn_budget=self.plan.turn_budget,experiment_budget=self.plan.experiment_budget,
                retain_branch=lambda doc:self._retain(epoch,doc),on_trace=on_trace)
            self._check("rollout")
            for row in alternatives:
                transition=trace.transitions[row["transition"]]
                if transition.role!=anchor or transition.sample.policy_ref!=start[anchor]:
                    raise PermissionError("anchor sample is not from current policy")
                value=self.critic.predict(transition.global_features)
                advantage=(1-self.plan.critic_mix)*row["advantage"]+self.plan.critic_mix*(trace.score["reward"]-value)
                credit[anchor].append((transition,advantage))
            credit_refs.append(self._retain(epoch,{"schema":"anvil.ctde-credit.v1",
                "trajectory_ref":trace_refs[-1],"anchor":anchor,"alternatives":alternatives,
                "opportunity_protocol_ref":OPPORTUNITY_REF,"scripted_prefix":prefix}))
            self.report_opportunity(anchor=anchor,phase="credit",
                decisions=sum(t.role==anchor for t in trace.transitions),credit=len(credit[anchor]),
                termination=trace.score["termination"],scripted_steps=len(prefix["scripted_actions"]),
                scripted_experiments=prefix["target_experiments"])
            traces.append(trace)
            self.curriculum.record(spec,trace.score["reward"])
        if any(not credit[r] for r in ROLES):
            raise RuntimeError("population rollout lacked one or more specialist roles; no actor updates")
        if start!={r:self.population.current[r].identity.checkpoint_ref for r in ROLES}:
            raise PermissionError("actors changed during synchronous collection")
        return credit,traces,trace_refs,credit_refs
