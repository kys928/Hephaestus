"""Manual runtime: exact two-actor rollout cache, no resident actors during updates."""
from collections import OrderedDict
from dataclasses import asdict
import gc
from hephaestus.schemas.anvil_ctde import digest,PolicyIdentity
from hephaestus.training.anvil_sequential import SequentialRuntime

class ManualSequentialRuntime(SequentialRuntime):
    def __init__(self,*args,role_memory,recovery,retain_role,restore_role,bounded_optimizer=False,sealed_salvage=None,**kwargs):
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
        self.sealed_salvage=dict(sealed_salvage or {})
        self._pending_update_key=None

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

    def _checkpoint_sealed(self,checkpoint,receipt,expected):
        # Durably retain bounded optimizer updates BEFORE cold verification.
        # The original expected fingerprints survive any later interruption.
        if self.optimizer_profile_ref is None or expected is None:return
        if self._pending_update_key is None:raise PermissionError("sealed update key absent")
        self.recovery.retain({"schema":"anvil.manual-sealed-update.v1",
            "update_ref":self._pending_update_key,"receipt":receipt,"checkpoint":checkpoint,
            "expected":{"model":expected[0],"optimizer":expected[1]}})
        self.retain_role(PolicyIdentity(receipt["role"],checkpoint["policy_ref"]))
        print("ANVIL_TRAINING_ROLE_SEALED="+receipt["role"],flush=True)

    def _recover_sealed(self,identity,records,replay,key,pending,legacy_ref):
        from hephaestus.training.anvil_bounded_adamw import BoundedCPUAdamW
        from hephaestus.training.anvil_sequential import tensor_fingerprint
        from hephaestus.training.anvil_checkpoint_salvage import verify_saved_model
        if self.optimizer_profile_ref is None:
            raise PermissionError("sealed recovery requires bounded optimizer")
        ref=pending["checkpoint"]["policy_ref"] if pending is not None else legacy_ref
        if legacy_ref is not None and ref!=legacy_ref:
            raise PermissionError("incident recovery identity differs")
        updated=PolicyIdentity(identity.role,ref)
        self.restore_role(updated)
        manifest=self.verify(updated)
        receipt=manifest["optimizer_receipt"]
        if (manifest["parent_policy_ref"]!=identity.checkpoint_ref or receipt["role"]!=identity.role
                or receipt["old_policy_ref"]!=identity.checkpoint_ref or receipt["optimizer_updates"]!=1
                or receipt["changed_parameters"]<=0 or receipt["role_replay_manifest_ref"]!=replay.manifest_ref
                or receipt.get("optimizer_profile_ref")!=self.optimizer_profile_ref
                or receipt.get("training_runtime_ref")!=self.training_runtime_ref):
            raise PermissionError("sealed specialist update lineage differs")
        if pending is not None:
            if pending["receipt"]!=receipt or pending["checkpoint"]["manifest"]!=manifest:
                raise PermissionError("sealed update record differs")
            expected=pending["expected"]
        else:
            # One explicitly identified incident, not arbitrary checkpoint adoption.
            from hephaestus.state.anvil_manual_recovery import SEALED_PLANNER_REF
            if ref!=SEALED_PLANNER_REF or identity.role!="planner" or receipt["changed_parameters"]!=7897835098:
                raise PermissionError("unapproved legacy checkpoint salvage")
            for repair in receipt.get("cached_likelihood_repairs",[]):
                t=records[repair["record"]][0].sample
                if repair["sample_ref"]!=digest({"prompt":t.prompt_ids,"generated":t.generated_ids,
                       "policy":t.policy_ref,"grammar":t.grammar_ref}):
                    raise PermissionError("legacy repair sample differs")
            expected=None
        actor=None
        try:
            self.report(identity.role,"sealed_checkpoint_restore")
            actor=self._load(updated,False)
            actor.reference=None
            model_ref=(tensor_fingerprint(actor.model.state_dict()) if expected is not None
                       else verify_saved_model(actor.model,self.path(updated)))
        finally:
            del actor
            self.release()
        optimizer_ref=BoundedCPUAdamW.verify_checkpoint(self.path(updated))
        observed={"model":model_ref,"optimizer":optimizer_ref}
        if expected is not None and observed!=expected:
            raise ValueError("sealed cold checkpoint differs from pre-save tensors")
        checkpoint={"policy_ref":ref,"manifest":manifest,"path":str(self.path(updated)),
            "cold_reload_verified":True,"tensor_fingerprints":observed,
            "pre_save_tensor_fingerprints_verified":expected is not None,
            "verification_mode":"pre_save_tensor_comparison" if expected is not None else "sealed_safetensors_and_optimizer_index",
            "recovered_sealed_checkpoint":True}
        self.recovery.retain({"schema":"anvil.manual-role-update.v1","update_ref":key,
            "receipt":receipt,"checkpoint":checkpoint})
        print("ANVIL_TRAINING_ROLE_RECOVERED="+identity.role,flush=True)
        return receipt,checkpoint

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
            if identity.role in self.sealed_salvage and checkpoint["policy_ref"]!=self.sealed_salvage[identity.role]:
                raise PermissionError("persisted incident checkpoint identity differs")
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
        _,pending=self.recovery.matching("anvil.manual-sealed-update.v1",lambda d:d["update_ref"]==key)
        _,prior_pending=self.recovery.matching("anvil.manual-sealed-update.v1",
            lambda d:d["receipt"]["role"]==identity.role and d["receipt"]["old_policy_ref"]==identity.checkpoint_ref)
        if prior_pending is not None and (pending is None or prior_pending!=pending):
            raise PermissionError("sealed specialist update binding differs; refusing to retrain")
        legacy_ref=self.sealed_salvage.get(identity.role)
        if pending is not None or legacy_ref is not None:
            return self._recover_sealed(identity,records,replay,key,pending,legacy_ref)
        self._pending_update_key=key
        try:
            receipt,checkpoint=super().update(identity,records,replay,rows,restore_optimizer=restore_optimizer)
        finally:self._pending_update_key=None
        if self.optimizer_profile_ref is None or not self.verify_reload:
            self.retain_role(PolicyIdentity(identity.role,checkpoint["policy_ref"]))
        else:
            checkpoint.update(pre_save_tensor_fingerprints_verified=True,
                              verification_mode="pre_save_tensor_comparison")
        self.recovery.retain({"schema":"anvil.manual-role-update.v1","update_ref":key,
            "receipt":receipt,"checkpoint":checkpoint})
        print("ANVIL_TRAINING_ROLE_PERSISTED="+identity.role,flush=True)
        return receipt,checkpoint
