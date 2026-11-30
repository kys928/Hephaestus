"""Content-addressed, append-only research episode/trajectory retention."""
from hephaestus.schemas.anvil_ctde import canonical,digest
from hephaestus.storage.verified import read_verified_json
from hephaestus.state.execution_ownership import execution_owner

class CooperativeJournal:
    def __init__(self,repository,artifacts):
        self.repository=repository;self.artifacts=artifacts
    def put(self,doc):
        return self.artifacts.put_bytes(canonical(doc),expected_hash=digest(doc),
                    media_type="application/json").artifact_ref
    def retain(self,episode_id,record):
        ref=self.put(record)
        row={"episode_id":episode_id,"trajectory_ref":ref}
        with execution_owner(self.repository,"anvil-ctde",episode_id):
            self.repository.append("anvil.ctde.trajectories",row,operation_id=ref)
        return ref
    def read(self,ref):
        return read_verified_json(self.artifacts,ref,limit=64*1024*1024)
