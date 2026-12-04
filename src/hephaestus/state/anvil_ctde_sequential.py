"""Host-local, append-only sequential CTDE publication and round recovery."""
from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
from hephaestus.schemas.anvil_ctde import ROLES,digest
from hephaestus.state.execution_ownership import execution_owner

class SequentialJournal:
    collection="anvil.ctde.sequential_frontiers"
    def __init__(self,journal,campaign_id):
        self.journal=journal
        self.campaign_id=campaign_id

    @contextmanager
    def owner(self):
        with execution_owner(self.journal.repository,"anvil-ctde-sequential",self.campaign_id):
            yield

    def frontiers(self):
        rows=[r for r in self.journal.repository.all(self.collection)
              if r["campaign_id"]==self.campaign_id]
        previous=None
        for index,row in enumerate(rows):
            doc=self.journal.read(row["frontier_ref"])
            if (doc["campaign_id"]!=self.campaign_id or doc["next_epoch"]!=index
                    or doc["previous_frontier_ref"]!=previous or row["next_epoch"]!=index
                    or set(doc["current"])!=set(ROLES) or set(doc["archive"])!=set(ROLES)):
                raise PermissionError("sequential population frontier chain differs")
            previous=row["frontier_ref"]
        return rows

    def save_small_state(self,state):
        import torch
        buf=BytesIO()
        torch.save(state,buf)
        raw=buf.getvalue()
        ref="sha256:"+sha256(raw).hexdigest()
        return self.journal.artifacts.put_bytes(raw,expected_hash=ref,
                    media_type="application/octet-stream").artifact_ref

    def load_small_state(self,ref):
        import torch
        with self.journal.artifacts.open(ref) as stream:
            raw=stream.read(32*1024*1024+1)
        if len(raw)>32*1024*1024 or "sha256:"+sha256(raw).hexdigest()!=ref:
            raise ValueError("campaign state bytes/hash mismatch")
        return torch.load(BytesIO(raw),map_location="cpu",weights_only=True)

    def publish(self,doc):
        rows=self.frontiers()
        previous=rows[-1]["frontier_ref"] if rows else None
        if (doc["campaign_id"]!=self.campaign_id or doc["next_epoch"]!=len(rows)
                or doc["previous_frontier_ref"]!=previous
                or set(doc["current"])!=set(ROLES) or set(doc["archive"])!=set(ROLES)):
            raise PermissionError("out-of-order population publication")
        ref=self.journal.put(doc)
        row={"campaign_id":self.campaign_id,"next_epoch":doc["next_epoch"],"frontier_ref":ref}
        self.journal.repository.append(self.collection,row,
            operation_id=digest([self.collection,self.campaign_id,doc["next_epoch"]]))
        return ref
