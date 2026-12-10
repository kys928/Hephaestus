"""Research-only sequential CTDE campaign; recovery at committed round boundaries."""
from statistics import mean
from hephaestus.schemas.anvil_ctde import ROLES,PolicyIdentity,digest
from hephaestus.training.anvil_ctde_campaign import CTDECampaign
from hephaestus.research.anvil_curriculum import PartnerPopulation
from hephaestus.state.anvil_ctde_sequential import SequentialJournal

class SequentialCTDECampaign(CTDECampaign):
    """Reuse the resident campaign's actual rollouts, counterfactual credit,
    critic fit and preservation objective. Stage role checkpoints privately;
    the single durable frontier is the only published population.

    On interruption, restore the last committed whole round and recompute
    the incomplete round. Unpublished checkpoints are never selected as actors.
    Host-local state only; no cross-Pod recovery or provider authority implied.
    """
    def __init__(self,plan,*,initial,runtime,critic,curriculum,role_replay,journal,authorize):
        if set(initial)!=set(ROLES) or set(role_replay)!=set(ROLES):
            raise ValueError("exact five-role population and replay required")
        self.initial=dict(initial)
        for role,ref in self.initial.items():PolicyIdentity(role,ref)
        self.plan=plan;self.runtime=runtime;self.critic=critic
        self.curriculum=curriculum;self.role_replay=role_replay;self.journal=journal
        self.authorize=authorize
        self.frontiers=SequentialJournal(journal,plan.campaign_id)

    def _state(self):
        import torch
        return {"critic":self.critic.model.state_dict(),
                "critic_optimizer":self.critic.optimizer.state_dict(),
                "curriculum_rng":self.curriculum.rng.getstate(),
                "curriculum_window":self.curriculum.window,
                "curriculum_history":[(k,list(v)) for k,v in sorted(self.curriculum.history.items())],
                "population_rng":self.population.rng.getstate(),
                "torch_rng":torch.random.get_rng_state(),
                "cuda_rng":torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}

    def _restore_state(self,state):
        import torch
        if state["curriculum_window"]!=self.curriculum.window:
            raise PermissionError("curriculum window differs on resume")
        self.critic.model.load_state_dict(state["critic"],strict=True)
        self.critic.optimizer.load_state_dict(state["critic_optimizer"])
        self.curriculum.rng.setstate(state["curriculum_rng"])
        self.curriculum.history.clear()
        for key,values in state["curriculum_history"]:
            self.curriculum.history[tuple(key)].extend(values)
        self.population.rng.setstate(state["population_rng"])
        torch.random.set_rng_state(state["torch_rng"])
        if state["cuda_rng"]:
            if len(state["cuda_rng"])!=torch.cuda.device_count():
                raise PermissionError("CUDA RNG roster differs on resume")
            torch.cuda.set_rng_state_all(state["cuda_rng"])

    def _population(self,current,archive):
        return PartnerPopulation({r:self.runtime.policy(r,current[r]) for r in ROLES},
            {r:[self.runtime.policy(r,ref) for ref in archive[r]] for r in ROLES},seed=self.plan.seed)

    def run(self,specs):
        specs=list(specs)
        if not specs or any(s.split!="train" for s in specs):
            raise PermissionError("only train scenarios admitted")
        binding=digest({"plan_ref":self.plan.ref,"runtime_ref":self.runtime.ref,
                        "initial":self.initial,"scenarios":[s.identity for s in specs],
                        "replay":{r:self.role_replay[r].manifest_ref for r in ROLES}})
        results=[]
        with self.frontiers.owner():
            self._check("rollout")
            rows=self.frontiers.frontiers()
            if not rows:
                self.population=self._population(self.initial,{r:[] for r in ROLES})
                initial_doc={"schema":"anvil.ctde-sequential-frontier.v1",
                    "campaign_id":self.plan.campaign_id,"binding":binding,"next_epoch":0,
                    "current":self.initial,"archive":{r:[] for r in ROLES},
                    "state_ref":self.frontiers.save_small_state(self._state()),
                    "previous_frontier_ref":None,"result_ref":None}
                self.frontiers.publish(initial_doc)
                rows=self.frontiers.frontiers()
            latest=self.journal.read(rows[-1]["frontier_ref"])
            if latest["binding"]!=binding or latest["next_epoch"]>self.plan.epochs:
                raise PermissionError("campaign plan, runtime, replay or corpus changed")
            for row in rows[1:]:
                previous=self.journal.read(row["frontier_ref"])
                if previous["binding"]!=binding:raise PermissionError("campaign history binding differs")
                result=self.journal.read(previous["result_ref"])
                results.append(dict(result,result_ref=previous["result_ref"]))
            for role in ROLES:
                for ref in set([latest["current"][role],*latest["archive"][role]])-{self.initial[role]}:
                    self.runtime.verify(PolicyIdentity(role,ref))
            self.population=self._population(latest["current"],latest["archive"])
            self._restore_state(self.frontiers.load_small_state(latest["state_ref"]))
            previous_ref=rows[-1]["frontier_ref"]
            try:
                for epoch in range(latest["next_epoch"],self.plan.epochs):
                    self._check("rollout")
                    start={r:self.population.current[r].identity.checkpoint_ref for r in ROLES}
                    start_ref=self._retain(epoch,{"schema":"anvil.ctde-sequential-intent.v1",
                         "binding":binding,"epoch":epoch,"policies":start,"frontier_ref":previous_ref})
                    credit,traces,trace_refs,credit_refs=self.collect_epoch(epoch,specs,start)
                    self.runtime.release()
                    self._check("critic_update")
                    value_loss=self.critic.fit(traces)
                    updated={}
                    for role in ROLES:
                        self._check("actor_update:"+role)
                        replay=self.role_replay[role]
                        rows=replay.sample(self.plan.replay_batch,self.plan.seed+epoch)
                        identity=PolicyIdentity(role,start[role])
                        receipt,checkpoint=self.runtime.update(identity,credit[role],replay,rows,
                              restore_optimizer=start[role]!=self.initial[role])
                        ref=self._retain(epoch,{"schema":"anvil.ctde-role-update.v1","receipt":receipt,
                                               "checkpoint":checkpoint})
                        updated[role]={"policy_ref":checkpoint["policy_ref"],"receipt_ref":ref}
                    current={r:updated[r]["policy_ref"] for r in ROLES}
                    archive={r:[a.identity.checkpoint_ref for a in self.population.archive[r]]+[current[r]]
                             for r in ROLES}
                    result={"schema":"anvil.ctde-epoch-result.v1","epoch":epoch,"intent_ref":start_ref,
                            "trajectory_refs":trace_refs,"credit_refs":credit_refs,"roles":updated,
                            "critic_loss":value_loss,"mean_train_reward":mean(t.score["reward"] for t in traces),
                            "actual_actor_optimizer_updates":len(updated),"production_promotion_authorized":False}
                    result_ref=self._retain(epoch,result)
                    # Verify every role before the one population publication.
                    for role in ROLES:self.runtime.verify(PolicyIdentity(role,current[role]))
                    next_doc={"schema":"anvil.ctde-sequential-frontier.v1","campaign_id":self.plan.campaign_id,
                         "binding":binding,"next_epoch":epoch+1,"current":current,"archive":archive,
                         "state_ref":self.frontiers.save_small_state(self._state()),
                         "previous_frontier_ref":previous_ref,"result_ref":result_ref}
                    self._check("publish_population")
                    previous_ref=self.frontiers.publish(next_doc)
                    rng=self.population.rng.getstate()
                    self.population=self._population(current,archive)
                    self.population.rng.setstate(rng)
                    results.append(dict(result,result_ref=result_ref))
                return results
            finally:self.runtime.release()
