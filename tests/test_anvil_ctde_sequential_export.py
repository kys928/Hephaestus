"""Offline transfer and object-export helper tests; no cloud writes."""
from pathlib import Path
from io import BytesIO
from hashlib import sha256
import pytest
from importlib.util import spec_from_file_location,module_from_spec
_spec=spec_from_file_location("sequential_export",Path(__file__).resolve().parents[1]/"scripts"/"anvil_ctde_sequential_export.py")
_module=module_from_spec(_spec);_spec.loader.exec_module(_module)
copy_verified,hash_file,safe_relative,verify_export=(_module.copy_verified,_module.hash_file,_module.safe_relative,_module.verify_export)
from hephaestus.schemas.anvil_ctde import canonical,digest

def test_verified_export_member_no_overwrite(tmp_path):
    a=tmp_path/"a";a.write_bytes(b"checkpoint")
    b=tmp_path/"export"/"b"
    item=hash_file(a)
    copy_verified(a,b,item)
    assert hash_file(b)==item
    with pytest.raises(FileExistsError):copy_verified(a,b,item)
    with pytest.raises(PermissionError):safe_relative("../escape")
    with pytest.raises(ValueError):copy_verified(a,tmp_path/"bad",dict(item,sha256="0"*64))

def test_export_commitment_detects_corruption(tmp_path):
    a=tmp_path/"state";a.write_bytes(b"state")
    doc={"schema":"anvil.ctde-population-export.v1","files":{"state":hash_file(a)},"total_bytes":5}
    (tmp_path/"population.json").write_bytes(canonical(doc))
    assert verify_export(tmp_path,digest(doc))==doc
    a.write_bytes(b"wrong")
    with pytest.raises(ValueError):verify_export(tmp_path,digest(doc))

def test_staging_validates_every_byte_and_no_overwrite(tmp_path,monkeypatch):
    import json
    from hephaestus.schemas.anvil_ctde import ROLES
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    import anvil_ctde_sequential_stage as stage
    header=json.dumps({"weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}).encode()
    payload=len(header).to_bytes(8,"little")+header+b"\x00"*4
    index=json.dumps({"weight_map":{"weight":"model-00001-of-00001.safetensors"}}).encode()
    members={"model-00001-of-00001.safetensors":payload,"model.safetensors.index.json":index}
    manifest={r:{"model_id":"fixture/"+r,"revision":"a"*40,"files":{
        n:{"bytes":len(v),"sha256":sha256(v).hexdigest()} for n,v in members.items()}} for r in ROLES}
    monkeypatch.setattr(stage,"MAX_BYTES",3*sum(map(len,members.values())))
    cache=tmp_path/"cache"
    hits=[]
    def download(url,timeout):
        hits.append(url)
        return BytesIO(members[url.rsplit("/",1)[1]])
    result=stage.stage_missing(manifest,cache,download=download)
    assert result["all_bytes_verified"] and len(hits)==6
    stage.stage_missing(manifest,cache,download=download)
    assert len(hits)==6
    path=cache/"models--fixture--controller"/"snapshots"/("a"*40)/"model-00001-of-00001.safetensors"
    path.write_bytes(b"bad")
    with pytest.raises(ValueError):stage.stage_missing(manifest,cache,download=download)
