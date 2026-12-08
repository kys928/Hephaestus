"""CPU fixtures for the actual active-copy and off-Pod telemetry paths."""
import hashlib
import importlib
import json
import os
import struct
import sys
import time
from datetime import datetime,timedelta,timezone
from pathlib import Path
from subprocess import CompletedProcess
from threading import Lock
from types import SimpleNamespace
import pytest

ROOT=Path(__file__).resolve().parents[1]
def script(name,monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/"scripts"))
    return importlib.import_module(name)

def fixture_cache(tmp_path):
    source=tmp_path/"global";source.mkdir()
    manifest={}
    for role in ("diagnosis","planner"):
        model="fixture/"+role;revision="a"*40
        snap=source/("models--fixture--"+role)/"snapshots"/revision
        snap.mkdir(parents=True)
        weights="model-00001-of-00001.safetensors"
        header=json.dumps({"weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}).encode()
        files={weights:struct.pack("<Q",len(header))+header+struct.pack("<f",1.0),
            "model.safetensors.index.json":json.dumps({"weight_map":{"weight":weights}}).encode(),
            "config.json":b"{}"}
        for name,data in files.items():(snap/name).write_bytes(data)
        manifest[role]={"model_id":model,"revision":revision,"files":{
            name:{"bytes":len(data),"sha256":hashlib.sha256(data).hexdigest()} for name,data in files.items()}}
    raw=json.dumps(manifest,sort_keys=True).encode();path=tmp_path/"manifest.json";path.write_bytes(raw)
    return source,path,hashlib.sha256(raw).hexdigest(),sum(x["bytes"] for r in manifest.values() for x in r["files"].values())

def test_parallel_active_copy_and_actual_hash_rejection(tmp_path,monkeypatch):
    m=script("anvil_ctde_active_cache",monkeypatch)
    src,manifest,ref,total=fixture_cache(tmp_path)
    progress=[]
    args=dict(deadline=datetime.now(timezone.utc)+timedelta(seconds=30),manifest_path=manifest,
        expected_ref=ref,expected_bytes=total,reserve_bytes=0,workers=4)
    dst=tmp_path/"local"
    result=m.stage_active_cache(src,dst,progress=lambda **x:progress.append(x),**args)
    assert result["bytes"]==total and result["files"]==6 and result["workers"]==4
    assert result["source_sha256_verified_during_copy"] and result["local_index_verified"]
    assert result["local_independent_full_readback"] is False
    assert progress[-1]["done"]==total and progress[-1]["files"]==6
    for p in src.rglob("*"):
        if p.is_file():assert (dst/p.relative_to(src)).read_bytes()==p.read_bytes()
    victim=next(src.rglob("*.safetensors"));data=victim.read_bytes()
    victim.write_bytes(data[:-1]+bytes([data[-1]^1]))
    with pytest.raises(ValueError,match="model payload differs"):
        m.stage_active_cache(src,tmp_path/"bad",**args)

def test_live_cursor_and_safe_native_failure(tmp_path,monkeypatch):
    g=script("anvil_live_pod_gateway",monkeypatch)
    path=tmp_path/"telemetry.jsonl";path.touch()
    monkeypatch.setenv("ANVIL_TELEMETRY_PATH",str(path))
    assert g.telemetry_emit("stage",stage="gateway_ready")
    assert g.telemetry_emit("progress",rank=0,stage="diagnosis_rollout",done=1,total=192)
    first=g.telemetry_batch(path,0)
    assert len(first["events"])==2 and first["next_cursor"]==path.stat().st_size
    with pytest.raises(ValueError):g.telemetry_batch(path,1)
    with pytest.raises(ValueError):g.telemetry_emit("stage",stage="secret_unapproved")
    with pytest.raises(ValueError):g.telemetry_emit("progress",rank=0,stage="diagnosis_rollout",done=2,total=1)
    result=g.stream_distributed([sys.executable,"-c",
        "import sys; print('Watchdog caught collective operation timeout secret-value',file=sys.stderr);sys.exit(1)"],
        cwd=tmp_path,env=dict(os.environ),timeout=10,step="cuda_qualification")
    assert result.returncode==1
    second=g.telemetry_batch(path,first["next_cursor"])
    assert [r["kind"] for r in second["events"]]==["native_failure","process_exit"]
    assert second["events"][0]["reason"]=="nccl_collective_timeout"
    assert b"secret-value" not in path.read_bytes()

def test_offpod_observer_retains_ordered_immutable_events(tmp_path,monkeypatch):
    g=script("anvil_live_pod_gateway",monkeypatch)
    m=script("anvil_ctde_observe",monkeypatch)
    path=tmp_path/"worker.jsonl";path.touch()
    monkeypatch.setenv("ANVIL_TELEMETRY_PATH",str(path))
    class Client:
        def request(self,url):return g.telemetry_batch(path,int(url.rsplit("/",1)[1]))
    class Mailbox:
        def __init__(self):self.rows={}
        def publish_message(self,name,doc):
            if name in self.rows:assert self.rows[name]==doc
            self.rows[name]=doc
    box=Mailbox()
    g.telemetry_emit("stage",stage="gateway_ready")
    ob=m.LiveObserver(Client(),box,tmp_path/"offpod",pod="testpod123",activation="a"*40,plan_ref="sha256:"+"b"*64)
    ob.start()
    g.telemetry_emit("stage",rank=0,stage="diagnosis_optimizer")
    g.telemetry_emit("failure",rank=1,reason="cuda_runtime",exception="RuntimeError")
    ob.stop_collection()
    report=ob.finish()
    assert report["complete_through_final_drain"] and report["events_received"]==3
    assert report["retained_cursor"]==report["cursor"]==path.stat().st_size
    assert (tmp_path/"offpod"/"telemetry.jsonl").read_bytes()==path.read_bytes()
    chunks=list(box.rows.values());assert chunks[0]["cursor"]==0 and chunks[-1]["next_cursor"]==path.stat().st_size
    assert [r for c in chunks for r in c["events"]]==g.telemetry_batch(path,0)["events"]

def test_dashboard_marks_stale_heartbeat_without_inventing_gpu_values(monkeypatch):
    m=script("anvil_ctde_watch",monkeypatch)
    row={"kind":"metrics","rank":-1,"ts_ms":1000,"cpu_percent":None,"cpu_count":4,
        "memory_used_bytes":0,"memory_total_bytes":1,"disk_free_bytes":0,"gpus":[]}
    text=m.render(row,{},[],1000,None,clock=8000)
    assert "STALE" in text and "GPU metrics unavailable" in text
    assert "Rank 0: awaiting events" in text
