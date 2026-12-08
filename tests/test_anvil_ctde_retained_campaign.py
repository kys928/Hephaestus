"""CPU-only tests for cached five-role staging and retained scope boundaries."""
import hashlib,json,struct
from copy import deepcopy
from datetime import datetime,timedelta,timezone
from pathlib import Path
from types import SimpleNamespace
import pytest
from hephaestus.schemas.anvil_ctde import ROLES,digest

ROOT=Path(__file__).resolve().parents[1]

def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/"scripts"))
    import anvil_ctde_sequential_stage as stage
    import anvil_ctde_sequential_evidence as ev
    return stage,ev

def test_retention_scope_never_inferred_from_disposable(monkeypatch):
    _,ev=modules(monkeypatch)
    plan={"campaign":{"epochs":1},"retention":deepcopy(ev.RETAINED),
          "protected_evaluation":False,"production_promotion":False}
    assert ev.retained_scope(plan)==ev.RETAINED
    for key,value in (("protected_evaluation",True),("production_promotion",True),
                      ("campaign",{"epochs":2}),("retention",ev.RETENTION),("export",{})):
        with pytest.raises(PermissionError):ev.retained_scope(dict(plan,**{key:value}))
    bad=deepcopy(plan);bad["retention"]["maximum_export_bytes"]+=1
    with pytest.raises(PermissionError):ev.retained_scope(bad)

def test_export_receipt_identity_and_bounds(monkeypatch):
    _,ev=modules(monkeypatch)
    activation="a"*40;frontier="sha256:"+"b"*64
    doc={"frontier_ref":frontier,"readback_verified":True,"population_export_ref":"sha256:"+"c"*64,
         "total_bytes":100,"destination":"/workspace-global/anvil-ctde-population-exports-v1/"+activation}
    args=dict(frontier_ref=frontier,activation=activation,maximum_bytes=100)
    assert ev.validate_export_receipt(doc,**args)==doc
    for k,v in (("total_bytes",101),("total_bytes",True),("readback_verified",False),
                ("destination","/workspace-global/other"),("frontier_ref","wrong")):
        with pytest.raises(PermissionError):ev.validate_export_receipt(dict(doc,**{k:v}),**args)

def test_parallel_five_role_copy_uses_both_existing_cache_roots(tmp_path,monkeypatch):
    stage,_=modules(monkeypatch)
    from anvil_ctde_active_cache import ACQUIRED_PREFIX
    mount=tmp_path/"global";mount.mkdir()
    manifest={};payloads={}
    for role in ROLES:
        revision="a"*40
        source=mount/(ACQUIRED_PREFIX if role in stage.MISSING else stage.PRIORITY_DIR)/("models--fixture--"+role)/"snapshots"/revision
        source.mkdir(parents=True)
        name="model-00001-of-00001.safetensors"
        header=json.dumps({"weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}).encode()
        files={name:struct.pack("<Q",len(header))+header+b"\x00"*4,
              "model.safetensors.index.json":json.dumps({"weight_map":{"weight":name}}).encode()}
        for n,b in files.items():(source/n).write_bytes(b)
        manifest[role]={"model_id":"fixture/"+role,"revision":revision,"files":{
            n:{"bytes":len(b),"sha256":hashlib.sha256(b).hexdigest()} for n,b in files.items()}}
        payloads[role]=source
    total=sum(x["bytes"] for r in manifest.values() for x in r["files"].values())
    progress=[];args=dict(volume=SimpleNamespace(mount_path=mount),deadline=datetime.now(timezone.utc)+timedelta(seconds=30),
        progress=lambda **x:progress.append(x),workers=4,expected_bytes=total,expected_files=10)
    dst=tmp_path/"local"
    result=stage._copy_cached_population(manifest,dst,**args)
    assert result["payload_bytes"]==total and result["files"]==10
    assert result["source_sha256_verified_during_copy"] and result["local_index_verified"]
    assert progress[-1]["done"]==total
    for role,source in payloads.items():
        local=dst/("models--fixture--"+role)/"snapshots"/("a"*40)
        assert all((local/p.name).read_bytes()==p.read_bytes() for p in source.iterdir())
    victim=next(payloads["judge"].glob("*.safetensors"))
    raw=victim.read_bytes();victim.write_bytes(raw[:-1]+b"\x01")
    with pytest.raises(ValueError,match="model payload differs"):
        stage._copy_cached_population(manifest,tmp_path/"bad",**args)

def test_five_role_telemetry_admission(monkeypatch):
    modules(monkeypatch)
    import anvil_live_pod_gateway as g
    for role in ROLES:
        for phase in ("load","rollout","optimizer","checkpoint_save","checkpoint_restore"):
            row={"kind":"stage","rank":0,"ts_ms":1000,"stage":role+"_"+phase}
            assert g.validate_telemetry(row)==row
    for name in ("model_staging","cooperative_round","population_export","evidence_ready"):
        assert g.validate_telemetry({"kind":"stage","rank":0,"ts_ms":1000,"stage":name})


def test_parallel_export_reads_each_destination_once_and_rejects_corruption(tmp_path,monkeypatch):
    modules(monkeypatch)
    import anvil_ctde_sequential_export as ex
    from collections import Counter
    from threading import Lock,Barrier
    source=tmp_path/"source";source.mkdir()
    target=tmp_path/"target";target.mkdir()
    files={}
    for i in range(4):
        p=source/f"part-{i}";p.write_bytes(bytes([i])*1024)
        files[p.name]=ex.hash_file(p)
    readbacks=Counter();lock=Lock();original=ex.hash_file
    rendezvous=Barrier(4,timeout=10)
    def observed(path,**kwargs):
        with lock:readbacks[Path(path)]+=1
        rendezvous.wait()
        return original(path,**kwargs)
    monkeypatch.setattr(ex,"hash_file",observed)
    progress=[]
    result=ex.parallel_transfer(source,target,files,workers=4,progress=lambda **r:progress.append(r))
    assert result["workers"]==4 and result["source_bytes_read"]==result["destination_bytes_read"]==4096
    assert readbacks==Counter({target/name:1 for name in files})
    assert progress[-1]["done"]==progress[-1]["total"]==8192
    monkeypatch.setattr(ex,"hash_file",original)
    (source/"part-0").write_bytes(b"x"*1024)
    bad=tmp_path/"bad";bad.mkdir()
    with pytest.raises(ValueError,match="readback differs"):
        ex.parallel_transfer(source,bad,files,workers=4)
    assert not (bad/"population.json").exists()
    expired=tmp_path/"expired";expired.mkdir()
    with pytest.raises(TimeoutError):
        ex.parallel_transfer(source,expired,files,deadline=datetime.now(timezone.utc)-timedelta(seconds=1))

def test_private_verifier_reuses_hashes_only_until_local_metadata_changes(tmp_path,monkeypatch):
    import os
    from hephaestus.training import anvil_ctde_checkpoint as cp
    from hephaestus.schemas.anvil_ctde import canonical
    payload=b"original"
    manifest={"files":{"weights":{"bytes":len(payload),"sha256":hashlib.sha256(payload).hexdigest()}}}
    path=tmp_path/("policy-"+digest(manifest)[7:]);path.mkdir()
    (path/"manifest.json").write_bytes(canonical(manifest))
    weight=path/"weights";weight.write_bytes(payload)
    calls=[];original=cp._file_hash
    def counted(p):
        calls.append(p);return original(p)
    monkeypatch.setattr(cp,"_file_hash",counted)
    verify=cp.PrivateCheckpointVerifier(tmp_path)
    assert verify(path)==manifest and verify(path)==manifest
    assert calls==[weight]
    # Same size and restored mtime still changes ctime; no cached admission.
    st=weight.stat();weight.write_bytes(b"modified")
    os.utime(weight,ns=(st.st_atime_ns,st.st_mtime_ns))
    with pytest.raises(ValueError,match="file bytes differ"):verify(path)
    assert calls==[weight,weight]
    with pytest.raises(ValueError,match="file bytes differ"):cp.PrivateCheckpointVerifier(tmp_path)(path)
