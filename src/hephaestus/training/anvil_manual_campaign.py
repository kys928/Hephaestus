"""Resume authentic opportunities without changing the CTDE objective."""
from dataclasses import asdict,replace
from hashlib import sha256
from statistics import mean
from hephaestus.schemas.anvil_ctde import ROLES,digest
from hephaestus.research.anvil_role_opportunity import prepare_opportunity,OPPORTUNITY_REF
from hephaestus.training.anvil_ctde import rollout,verify_rollout,replay_document,counterfactual_advantages
from hephaestus.training.anvil_ctde_opportunity_campaign import OpportunitySequentialCampaign

class ManualOpportunityCampaign(OpportunitySequentialCampaign):
    def __init__(self,*args,recovery,recover_only=False,**kwargs):
        super().__init__(*args,**kwargs)
        if self.plan.alternatives!=1:raise PermissionError("manual recovery requires original one-branch protocol")
        self.recovery=recovery;self.recover_only=bool(recover_only)

    def _retain(self,epoch,document):
        ref=super()._retain(epoch,document)
        self.recovery.retain(document)
        return ref

    def collect_epoch(self,epoch,specs,start):
        credit={r:[] for r in ROLES};traces=[];trace_refs=[];credit_refs=[]
        for anchor in ROLES:
            self._check("rollout")
            spec=self.curriculum.choose(specs)
            team=self.population.team(anchor=anchor,archive_probability=self.plan.archive_probability)
            roster={r:team[r].identity.checkpoint_ref for r in ROLES}
            seed=int(sha256(f"{self.plan.seed}:{epoch}:{anchor}:0".encode()).hexdigest()[:15],16)
            ep,prefix=prepare_opportunity(spec,anchor,token_budget=self.plan.token_budget,
                turn_budget=self.plan.turn_budget,experiment_budget=self.plan.experiment_budget)
            state=ep.state()
            tref,doc=self.recovery.matching("anvil.cooperative-trajectory.v1",
                lambda d:d["seed"]==seed and d["team"]==roster and bool(d["transitions"])
                    and d["transitions"][0]["role"]==anchor
                    and digest(d["transitions"][0]["prefix"])==prefix["prefix_state_ref"])
            reused_trace=doc is not None
            if reused_trace:
                trace=replay_document(doc,initial_prefix=state)
            else:
                if self.recover_only:raise PermissionError("completed trajectory absent; refusing regeneration: "+anchor)
                trace=rollout(ep,team,seed)
                verify_rollout(trace,initial_prefix=state)
            if trace.transitions[0].role!=anchor or digest(trace.transitions[0].prefix)!=prefix["prefix_state_ref"]:
                raise PermissionError("sampled opportunity differs")
            if reused_trace:
                from hephaestus.control.anvil_cooperative import CooperativeEpisode
                cold=CooperativeEpisode.restore(state)
                for t in trace.transitions:
                    if t.global_features!=cold.critic_features():raise PermissionError("recovered critic features differ")
                    cold.step(t.sample.action,token_count=t.sample.tokens)
            trace_refs.append(self._retain(epoch,trace.document()))
            if tref and trace_refs[-1]!=tref:raise PermissionError("reconstructed trajectory identity differs")
            active=[(i,t) for i,t in enumerate(trace.transitions) if t.role==anchor]
            print(f"ANVIL_TRAINING_ANCHOR={anchor} trace={'recovered' if reused_trace else 'collected'} branches={len(active)}",flush=True)
            alternatives=[];recovered=0
            for number,(i,t) in enumerate(active,1):
                self._check("rollout")
                pref=digest(t.prefix)
                bref,branch=self.recovery.matching("anvil.ctde-counterfactual-branch.v1",
                    lambda d:d["parent_prefix_ref"]==pref and d["trajectory"]["seed"]==seed
                        and d["trajectory"]["team"]==roster)
                if branch is not None:
                    result=replay_document(branch["trajectory"],initial_prefix=t.prefix)
                    alt=result.transitions[0].sample
                    if result.transitions[0].role!=anchor or alt.policy_ref!=start[anchor]:
                        raise PermissionError("recovered counterfactual policy differs")
                    if self._retain(epoch,branch)!=bref:raise PermissionError("branch commitment differs")
                    a={"action":alt.action,"return":result.score["reward"],"branch_ref":bref,
                       "policy_ref":alt.policy_ref,"sample_ref":digest(asdict(alt)),
                       "terminal_ref":digest(result.terminal_state),"tokens":result.score["tokens_used"],
                       "experiments":result.score["experiments"]}
                    baseline=mean([a["return"]])
                    row={"transition":i,"role":anchor,"observed_return":trace.score["reward"],
                         "counterfactual_baseline":baseline,"advantage":trace.score["reward"]-baseline,
                         "prefix_ref":pref,"alternatives":[a]}
                    recovered+=1
                else:
                    if self.recover_only:raise PermissionError("completed branch absent; refusing regeneration: "+anchor)
                    row=counterfactual_advantages(replace(trace,transitions=[t]),team,samples=1,
                        max_branches=self.plan.turn_budget,anchor=anchor,
                        retain_branch=lambda d:self._retain(epoch,d))[0]
                    row["transition"]=i
                alternatives.append(row)
                print(f"ANVIL_TRAINING_BRANCH={anchor} {number}/{len(active)} {'recovered' if branch is not None else 'collected'}",flush=True)
            if not alternatives:raise RuntimeError("no anchor credit")
            record={"schema":"anvil.ctde-credit.v1","trajectory_ref":trace_refs[-1],"anchor":anchor,
                "alternatives":alternatives,"opportunity_protocol_ref":OPPORTUNITY_REF,"scripted_prefix":prefix}
            _,prior=self.recovery.matching("anvil.ctde-credit.v1",
                lambda d:d["trajectory_ref"]==trace_refs[-1] and d["anchor"]==anchor)
            if prior is not None and digest(prior)!=digest(record):raise PermissionError("recovered credit differs")
            credit_refs.append(self._retain(epoch,record))
            for row in alternatives:
                transition=trace.transitions[row["transition"]]
                if transition.sample.policy_ref!=start[anchor]:raise PermissionError("stale policy sample")
                value=self.critic.predict(transition.global_features)
                advantage=(1-self.plan.critic_mix)*row["advantage"]+self.plan.critic_mix*(trace.score["reward"]-value)
                credit[anchor].append((transition,advantage))
            self.report_opportunity(anchor=anchor,phase="credit",decisions=len(active),credit=len(credit[anchor]),
                termination=trace.score["termination"],scripted_steps=len(prefix["scripted_actions"]),
                scripted_experiments=prefix["target_experiments"])
            traces.append(trace)
            self.curriculum.record(spec,trace.score["reward"])
            print(f"ANVIL_TRAINING_ANCHOR_COMPLETE={anchor} {len(traces)}/5 recovered_branches={recovered}/{len(active)}",flush=True)
        if any(not credit[r] for r in ROLES) or start!={r:self.population.current[r].identity.checkpoint_ref for r in ROLES}:
            raise PermissionError("incomplete or changed synchronous population")
        print("ANVIL_TRAINING_COLLECTION_COMPLETE=5/5; next=optimizer",flush=True)
        return credit,traces,trace_refs,credit_refs
