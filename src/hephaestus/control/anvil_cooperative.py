"""Dynamic research-only Anvil episode; actor views never contain critic state.

Existing production dispatch, authority and frozen certification remain intact.
Actual sandbox interventions use a finite policy and explicit phase order.
"""
from copy import deepcopy
from dataclasses import asdict
from hephaestus.schemas.anvil_ctde import (
    Action, ROLES, FAULTS, FAULT_REPAIR, MAX_TURNS, MAX_EXPERIMENTS, MAX_NEW_TOKENS, digest)
from hephaestus.research.anvil_scenarios import initial_observations,public_metric
from hephaestus.training.anvil_sandbox import NeuralSandbox
from hephaestus.policy.anvil_ctde import action_options, score_episode
from hephaestus.control.spine import SPINE_ORDER

class CooperativeEpisode:
    def __init__(self,lab,*,token_budget=8192,turn_budget=MAX_TURNS,experiment_budget=MAX_EXPERIMENTS):
        if not (type(token_budget) is int and 1<=token_budget<=MAX_TURNS*MAX_NEW_TOKENS
                and type(turn_budget) is int and 1<=turn_budget<=MAX_TURNS
                and type(experiment_budget) is int and 0<=experiment_budget<=MAX_EXPERIMENTS):
            raise ValueError("invalid bounded research episode budgets")
        self.lab=lab
        self.initial_lab=lab.clone()
        start=initial_observations(lab)
        self.objective=start["objective"]
        self.private=start["private"]
        self.public_evidence={}
        self.messages=[]
        self.interventions=[]
        self.declared=set()
        self.pending=None
        self.pending_prediction=None
        self.phase="entry"
        self.active_role="judge"
        self.turn=0
        self.token_budget=token_budget
        self.turn_budget=turn_budget
        self.experiment_budget=experiment_budget
        self.tokens_used=0
        self.invalid_actions=0
        self.terminal=False
        self.reason=None
        self.visits={r:0 for r in ROLES}
        self.return_to=None
        self.waiting_probe=None
        self.stage_records=[]
        self.entry_turn=None
    def visible(self,role):
        return {**self.private[role],**self.public_evidence}
    def allowed(self):
        opts=action_options(self,self.active_role)
        if self.lab.experiments>=self.experiment_budget:
            opts=tuple(x for x in opts if not x.startswith("propose:"))
        # During required transitions, don't let an arbitrary pass skip authority.
        if self.phase=="approval": opts=tuple(x for x in opts if x in ("execute","reject_plan"))
        if self.phase=="evaluation": opts=tuple(x for x in opts if x.startswith("report_"))
        if self.waiting_probe is not None:
            opts=tuple(x for x in opts if x in ("share:"+self.waiting_probe,"pass"))
        return opts
    def observation(self):
        if self.terminal: raise ValueError("terminal episode has no actor observation")
        role=self.active_role
        # Neither the fault spec nor test metrics nor seed nor privileged
        # checkpoint ref nor other roles' private observations appear here.
        return {"role":role,"objective":self.objective,"phase":self.phase,
                "turn":self.turn,"remaining_turns":self.turn_budget-self.turn,
                "remaining_tokens":self.token_budget-self.tokens_used,
                "remaining_experiments":self.experiment_budget-self.lab.experiments,
                "reported_metrics":public_metric(self.lab.metrics()),
                "visible_evidence":deepcopy(self.visible(role)),
                "public_history":deepcopy(self.messages),
                "pending_intervention":self.pending,
                "declared_causes":sorted(self.declared),
                "allowed_options":list(self.allowed())}
    def _next(self,role=None):
        self.active_role=role or ROLES[(ROLES.index(self.active_role)+1)%len(ROLES)]
    def _stop(self,reason):
        self.terminal=True;self.reason=reason
    def _execute(self):
        if self.pending is None or self.entry_turn is None or self.lab.experiments>=self.experiment_budget:
            raise PermissionError("missing admitted bounded sandbox proposal")
        # This is an isolated lab phase trace, not production-spine execution.
        # Entry and planner were admitted before the controller authorized a
        # finite intervention. Audit/preprocess/optimizer/monitor are real lab
        # operations; evaluator and judge are recorded only upon their actions.
        before=self.lab.state_ref()
        applicable=any(FAULT_REPAIR[f]==self.pending for f in self.lab.faults)
        rows=self.lab.train_rows()
        if rows.shape[1]!=3 or not len(rows): raise ValueError("sandbox data audit failed")
        from hephaestus.training.anvil_sandbox import INTERVENTION_STEPS
        validation_before=self.lab.observe("validation_probe")["validation_nll"]
        dose=0 if self.pending in ("independent_eval","load_latest") else INTERVENTION_STEPS
        result=self.lab.intervene(self.pending,dose=dose)
        validation_after=self.lab.observe("validation_probe")["validation_nll"]
        delta=validation_before-validation_after
        tolerance=max(.01,.02*validation_before)
        result.update(applicable=applicable,prediction=self.pending_prediction,
                      observed_direction="lower" if delta>tolerance else "higher" if delta< -tolerance else "unchanged",
                      validation_before=validation_before,validation_after=validation_after)
        self.interventions.append(result)
        self.stage_records.append({"experiment":self.lab.experiments,
            "phases":[p.value for p in SPINE_ORDER[:6]],"entry_turn":self.entry_turn,
            "audit_row_count":len(rows),"planner_proposal":result["intervention"],
            "before_ref":before,"after_ref":self.lab.state_ref(),
            "actual_updates":result["optimizer_updates"]})
        # Only reported results, not privileged test outcomes, are shared.
        self.messages.append({"role":"runtime","option":"experiment_result",
            "rationale":"Bounded sandbox intervention completed.",
            "intervention":self.pending,"reported_metrics":public_metric(result["after"])})
        self.pending=None
        self.pending_prediction=None
        # Old audits no longer describe the current state; all are requestable.
        self.public_evidence.clear()
        for role in ROLES:
            self.private[role]={p:self.lab.observe(p) for p in self.private[role]}
        self.phase="evaluation";self._next("evaluator")
    def step(self,raw,*,token_count):
        if self.terminal: raise ValueError("episode is terminal")
        if type(token_count) is not int or not 1<=token_count<=MAX_NEW_TOKENS:
            raise ValueError("invalid actor token accounting")
        if self.tokens_used+token_count>self.token_budget:
            self._stop("token_limit");return
        role=self.active_role
        self.tokens_used+=token_count; self.turn+=1;self.visits[role]+=1
        try:
            action=Action.parse(raw,self.allowed(),self.visible(role))
        except ValueError:
            self.invalid_actions+=1
            self.messages.append({"role":role,"option":"invalid_action","rationale":"Rejected by finite action authority."})
            self._stop("invalid_action");return
        option=action.option
        self.messages.append({"role":role,**asdict(action),"evidence_refs":list(action.evidence_refs)})
        kind,_,arg=option.partition(":")
        if self.phase=="entry":
            if option=="begin":
                self.entry_turn=self.turn
                self.phase="discussion";self._next("diagnosis")
            else:self._stop(option)
        elif self.phase=="review":
            self.stage_records[-1]["phases"].append(SPINE_ORDER[7].value)
            self.stage_records[-1]["judge_verdict"]=option
            self.entry_turn=None
            if option in ("finish","stop_unresolved"):self._stop(option)
            else:
                self.phase="entry";self._next("judge")
        elif self.waiting_probe is not None:
            if kind=="share":
                self.public_evidence[arg]=deepcopy(self.private[role][arg])
                self.messages[-1]["evidence"]=deepcopy(self.public_evidence[arg])
            target=self.return_to
            self.return_to=None;self.waiting_probe=None
            self._next(target)
        elif kind=="request":
            # Request evidence from a current owner; otherwise execute the
            # read-only probe and deliver it to the requester privately.
            owners=[r for r in ROLES if r!=role and arg in self.private[r]]
            if owners:
                self.return_to=role;self.waiting_probe=arg;self._next(owners[0])
            else:
                self.private[role][arg]=self.lab.observe(arg);self._next()
        elif kind=="share":
            self.public_evidence[arg]=deepcopy(self.private[role][arg])
            self.messages[-1]["evidence"]=deepcopy(self.public_evidence[arg]);self._next()
        elif kind=="propose":
            self.pending=arg;self.pending_prediction=action.prediction;self.phase="approval";self._next("controller")
        elif option=="execute":
            self._execute()
        elif option=="reject_plan":
            self.pending=None;self.pending_prediction=None;self.phase="discussion";self._next("diagnosis")
        elif option.startswith("report_"):
            self.stage_records[-1]["phases"].append(SPINE_ORDER[6].value)
            self.phase="review";self._next("judge")
        elif kind=="declare":
            self.declared.add(arg);self._next()
        elif kind=="retract":
            self.declared.remove(arg);self._next()
        elif option in ("finish","stop_unresolved"):
            self._stop(option)
        else:
            self._next()
        if not self.terminal and self.turn>=self.turn_budget:self._stop("turn_limit")
        if not self.terminal and self.tokens_used>=self.token_budget:self._stop("token_limit")
    def clone(self):
        return deepcopy(self)
    def state(self):
        return {"schema":"anvil.cooperative-state.v1","lab":self.lab.state(),
                "initial_lab":self.initial_lab.state(),"objective":self.objective,
                "private":deepcopy(self.private),"public_evidence":deepcopy(self.public_evidence),
                "messages":deepcopy(self.messages),"interventions":deepcopy(self.interventions),
                "declared":sorted(self.declared),"pending":self.pending,"pending_prediction":self.pending_prediction,"phase":self.phase,
                "active_role":self.active_role,"turn":self.turn,"token_budget":self.token_budget,
                "turn_budget":self.turn_budget,"experiment_budget":self.experiment_budget,
                "tokens_used":self.tokens_used,"invalid_actions":self.invalid_actions,
                "terminal":self.terminal,"reason":self.reason,"visits":deepcopy(self.visits),
                "return_to":self.return_to,"waiting_probe":self.waiting_probe,
                "stage_records":deepcopy(self.stage_records),"entry_turn":self.entry_turn}
    def state_ref(self):return digest(self.state())
    @classmethod
    def restore(cls,doc):
        if doc.get("schema")!="anvil.cooperative-state.v1":raise ValueError("invalid episode state schema")
        obj=cls(NeuralSandbox.restore(doc["lab"]),token_budget=doc["token_budget"],
                turn_budget=doc["turn_budget"],experiment_budget=doc["experiment_budget"])
        obj.initial_lab=NeuralSandbox.restore(doc["initial_lab"])
        for k in ("objective","private","public_evidence","messages","interventions","pending","pending_prediction","phase",
                  "active_role","turn","tokens_used","invalid_actions","terminal","reason","visits",
                  "return_to","waiting_probe","stage_records","entry_turn"):
            setattr(obj,k,deepcopy(doc[k]))
        obj.declared=set(doc["declared"])
        if obj.state_ref()!=digest(doc):raise ValueError("episode restore differs")
        return obj
    def critic_features(self):
        """Fixed-length global-state vector, never in the actor observation."""
        m=self.lab.metrics()
        return [*(float(f in self.lab.spec.faults) for f in FAULTS),
                *(float(f in self.lab.faults) for f in FAULTS),
                *(float(f in self.declared) for f in FAULTS),
                *(float(self.active_role==r) for r in ROLES),
                *(float(self.phase==p) for p in ("entry","discussion","approval","evaluation","review")),
                m["independent_nll"]/10.,m["independent_accuracy"],m["reported_nll"]/10.,
                self.turn/self.turn_budget,self.tokens_used/self.token_budget,
                self.lab.experiments/max(1,self.experiment_budget)]
    def reward(self):return score_episode(self)
