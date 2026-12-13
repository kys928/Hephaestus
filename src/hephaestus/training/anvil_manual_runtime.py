"""Manual runtime: exact two-actor rollout cache, no resident actors during updates."""
from collections import OrderedDict
from dataclasses import asdict
import gc
from hephaestus.schemas.anvil_ctde import digest,PolicyIdentity
from hephaestus.training.anvil_sequential import SequentialRuntime

class ManualSequentialRuntime(SequentialRuntime):
    def __init__(self,*args,role_memory,recovery,retain_role,restore_role,bounded_optimizer=False,**kwargs):
        if bounded_optimizer:
            from hephaestus.training.anvil_bounded_adamw import BoundedCPUAdamW,PROFILE_REF
            from pathlib import Path
            scratch=Path(args[0] if args else kwargs["root"])/".optimizer-work"
            kwargs.update(optimizer_factory=lambda model,**hyper:BoundedCPUAdamW(model,scratch=scratch,**hyper),
                          optimizer_profile_ref=PROFILE_REF)
        super().__init__(*args,**kwargs)
        self._rollout_cache=OrderedDict()
        self.role_memory=role_memory
        self.recovery=recovery;self.retain_role=retain_role;self.restore_role=restore_role

    def release(self):
        self._rollout_cache.clear()
        super().release()

    def sample(self,identity,observation,seed,max_tokens):
        import torch
        key=(identity.role,identity.checkpoint_ref)
        actor=self._rollout_cache.pop(key,None)
        if actor is None:
            need=self.role_memory[identity.role]["estimated_fp32_weights_bytes"]+8*1024**3
            while self._rollout_cache and (len(self._rollout_cache)>=2 or
                    torch.cuda.is_available() and torch.cuda.mem_get_info()[0]<need):
                self._rollout_cache.popitem(last=False)
                gc.collect()
                if torch.cuda.is_available():torch.cuda.empty_cache()
            self.report(identity.role,"load")
            try:actor=self.load_actor(identity,False)
            except torch.cuda.OutOfMemoryError:
                if not self._rollout_cache:raise
                self.release()
                print("ANVIL_ROLLOUT_CACHE_EVICTED=memory",flush=True)
                actor=self.load_actor(identity,False)
            if actor.identity!=identity or getattr(actor,"dirty",False):raise PermissionError("actor identity differs")
        self._rollout_cache[key]=actor
        self.report(identity.role,"rollout")
        with self._profile(actor):return actor.sample(observation,seed,max_tokens=max_tokens)

    def _optimize(self,actor,optimizer,records,replay,rows):
        # Judge's proven path and all existing recovery keys remain unchanged.
        # Only the manual BF16 specialists may take the exact cached fallback.
        if self.training_runtime_ref and actor.identity.role!="judge":
            from hephaestus.training.anvil_ctde import optimize_role
            return optimize_role(actor,optimizer,records,rows,replay_admission=replay.admits,
                                 repair_cached_likelihood=True)
        return super()._optimize(actor,optimizer,records,replay,rows)

    def update(self,identity,records,replay,rows,*,restore_optimizer):
        self.release()
        if not records or not rows or not replay.admits(rows):raise PermissionError("unadmitted update")
        key=digest({"runtime":self.ref,"identity":asdict(identity),"records":[[asdict(t),a] for t,a in records],
                    "replay":replay.manifest_ref,"rows":rows,"restore_optimizer":restore_optimizer})
        _,saved=self.recovery.matching("anvil.manual-role-update.v1",lambda d:d["update_ref"]==key)
        _,prior=self.recovery.matching("anvil.manual-role-update.v1",
            lambda d:d["receipt"]["role"]==identity.role and d["receipt"]["old_policy_ref"]==identity.checkpoint_ref)
        if prior is not None and (saved is None or prior!=saved):
            raise PermissionError("persisted specialist update binding differs; refusing to retrain")
        if saved is not None:
            receipt,checkpoint=saved["receipt"],saved["checkpoint"]
            updated=PolicyIdentity(identity.role,checkpoint["policy_ref"])
            if (receipt["old_policy_ref"]!=identity.checkpoint_ref or receipt["role"]!=identity.role
                    or receipt["changed_parameters"]<=0 or receipt["optimizer_updates"]!=1
                    or checkpoint["cold_reload_verified"] is not True):
                raise PermissionError("recovered optimizer receipt differs")
            self.restore_role(updated)
            manifest=self.verify(updated)
            if manifest["optimizer_receipt"]!=receipt or manifest["parent_policy_ref"]!=identity.checkpoint_ref:
                raise PermissionError("recovered checkpoint lineage differs")
            checkpoint=dict(checkpoint,path=str(self.path(updated)))
            print("ANVIL_TRAINING_ROLE_RECOVERED="+identity.role,flush=True)
            return receipt,checkpoint
        receipt,checkpoint=super().update(identity,records,replay,rows,restore_optimizer=restore_optimizer)
        self.retain_role(PolicyIdentity(identity.role,checkpoint["policy_ref"]))
        self.recovery.retain({"schema":"anvil.manual-role-update.v1","update_ref":key,
            "receipt":receipt,"checkpoint":checkpoint})
        print("ANVIL_TRAINING_ROLE_PERSISTED="+identity.role,flush=True)
        return receipt,checkpoint
