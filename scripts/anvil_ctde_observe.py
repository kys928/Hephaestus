"""Read-only live controller observer; no execution requests and no Pod ownership.

The TLS-pinned client pulls canonical records at one-second target cadence.
A separate retention thread batches immutable off-Pod mailbox chunks; a slow
S3 endpoint cannot stall model execution or prevent the cleanup fence.
"""
import json
from hashlib import sha256
from pathlib import Path
from queue import Queue,Empty,Full
from threading import Event,Thread
from time import monotonic
from anvil_live_pod_gateway import telemetry_line,MAX_TELEMETRY_BYTES
from hephaestus.storage.verified import canonical_bytes

class LiveObserver:
    def __init__(self,client,box,output,*,pod,activation,plan_ref):
        self.client,self.box=client,box
        self.output=Path(output);self.output.mkdir(parents=True,exist_ok=True)
        self.scope={"pod_id":pod,"activation":activation,"plan_ref":plan_ref}
        self.cursor=0;self.events=0;self.chunks=0;self.retained_cursor=0;self.last_ref=None
        self.poll_errors=0;self.retention_errors=0;self.queue_gap=False;self.final_drained=False
        self.queue=Queue(maxsize=256);self.stop=Event();self.writer_stop=Event()
        self.fetcher=Thread(target=self._collect,daemon=True);self.writer=Thread(target=self._persist,daemon=True)
        self.started=False
    def pull(self):
        doc=self.client.request("/telemetry/"+str(self.cursor))
        if not isinstance(doc,dict) or set(doc)!={"next_cursor","events"} or not isinstance(doc["events"],list) or len(doc["events"])>128:
            raise ValueError("telemetry batch shape")
        rows=doc["events"];raw=b"".join(telemetry_line(row) for row in rows)
        end=doc["next_cursor"]
        if type(end) is not int or end!=self.cursor+len(raw) or end>MAX_TELEMETRY_BYTES:
            raise ValueError("telemetry cursor discontinuity")
        if not rows:return 0
        with (self.output/"telemetry.jsonl").open("ab") as stream:
            stream.write(raw);stream.flush()
        for row in rows:print("CTDE_LIVE_EVENT="+json.dumps(row,sort_keys=True,separators=(",",":")),flush=True)
        if not self.queue_gap:
            try:self.queue.put_nowait((self.cursor,end,rows))
            except Full:
                self.queue_gap=True
                print("CTDE_TELEMETRY_RETENTION_GAP=queue_full",flush=True)
        self.cursor=end;self.events+=len(rows)
        return len(rows)
    def start(self):
        # Do not begin blind: a real gateway-ready event must be observable.
        if self.pull()==0:raise RuntimeError("live telemetry bootstrap absent")
        self.started=True;self.writer.start();self.fetcher.start()
    def _collect(self):
        while not self.stop.is_set():
            start=monotonic()
            try:self.pull()
            except Exception as exc:
                self.poll_errors+=1
                print("CTDE_TELEMETRY_POLL_ERROR="+type(exc).__name__,flush=True)
            self.stop.wait(max(0,1-(monotonic()-start)))
    def _persist(self):
        pending=[];started=None
        while not self.writer_stop.is_set() or not self.queue.empty() or pending:
            if sum(len(x[2]) for x in pending)<128:
                try:
                    pending.append(self.queue.get(timeout=.25))
                    if started is None:started=monotonic()
                except Empty:pass
            if not pending:continue
            if (sum(len(x[2]) for x in pending)<128 and monotonic()-started<5
                and not self.writer_stop.is_set()):continue
            rows=[row for _,_,batch in pending for row in batch]
            doc={"schema":"anvil.ctde-live-telemetry-chunk.v1",**self.scope,"sequence":self.chunks,
                 "cursor":pending[0][0],"next_cursor":pending[-1][1],"previous_ref":self.last_ref,"events":rows}
            try:
                if doc["cursor"]!=self.retained_cursor:raise ValueError("retention cursor gap")
                self.box.publish_message(f"telemetry-{self.chunks:06d}",doc)
                self.last_ref="sha256:"+sha256(canonical_bytes(doc)).hexdigest()
                self.chunks+=1;self.retained_cursor=doc["next_cursor"]
                pending=[];started=None
            except Exception as exc:
                self.retention_errors+=1
                print("CTDE_TELEMETRY_RETENTION_ERROR="+type(exc).__name__,flush=True)
                # The exact same immutable chunk is retried, not overwritten.
                if self.writer_stop.wait(1):return
    def stop_collection(self):
        if not self.started:return
        self.stop.set();self.fetcher.join(timeout=4)
        if self.fetcher.is_alive():return
        try:
            # One bounded final drain before resource teardown.
            for _ in range(4):
                if self.pull()<128:
                    self.final_drained=True;break
        except Exception as exc:
            self.poll_errors+=1
            print("CTDE_TELEMETRY_FINAL_POLL_ERROR="+type(exc).__name__,flush=True)
    def finish(self):
        self.writer_stop.set()
        if self.started:self.writer.join(timeout=8)
        return {"events_received":self.events,"cursor":self.cursor,"retained_cursor":self.retained_cursor,
                "chunks_retained":self.chunks,"last_chunk_ref":self.last_ref,"poll_errors":self.poll_errors,
                "retention_errors":self.retention_errors,"queue_gap":self.queue_gap,
                "final_drain_observed":self.final_drained,
                "complete_through_final_drain":self.final_drained and not self.queue_gap
                    and self.retained_cursor==self.cursor and not self.writer.is_alive()}
